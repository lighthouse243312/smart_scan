package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Where the pen is coloured, the last word on handwriting vs print goes to each pixel's own colour,
 * stroke by stroke (a red tick on a page written in black pen too). The steps before vote per ink piece, and a pen tick or circle touching a printed letter
 * makes one piece with it: the letter ("r" of "rich", "f" of "for", "s" of "is") went with the pen
 * and was erased. Measured on the user's pages: print is neutral (chroma ~2), the pen clearly
 * coloured (~25-30), so:
 *  - dark neutral pieces inside the handwriting layer, letter sized, beside printed text and
 *    neutral throughout (a dark bit of the pen's own stroke is not), go back to print, with
 *    their soft neutral rim;
 *  - print-under-the-pen pixels that are pen coloured are no print (they were drawn back as a
 *    smudge of the circle: "A_does", "B-yours").
 * Strokes in black pen (as neutral as print) are left alone: colour cannot tell them from print.
 * Mirrors ColourSplit in ios/Runner/ImageProcessingOpenCV.mm.
 */
object ColourSplit {
    @JvmStatic var enabled = true
    @JvmStatic var report = ""
    /** Set by [MultiPassEraser] while it re-detects on an erased page: then nothing is split. */
    @Volatile @JvmStatic var laterPass = false

    /** Pixels this dark (Lab L, 0-255) are a stroke's core. */
    private const val DARK_L = 120

    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat) {
        report = ""
        if (!enabled || laterPass) return
        val w = src.cols(); val h = src.rows(); val n = w * h
        val ch = FloatArray(n); val lum = ByteArray(n); val ca = FloatArray(n); val cb = FloatArray(n)
        run {
            // each pixel's own colour: at the working scale a 3x3 average already smears the pen's
            // red into the black letter it touches
            val lab = Mat(); Imgproc.cvtColor(src, lab, Imgproc.COLOR_BGR2Lab)
            val px = ByteArray(n * 3); lab.get(0, 0, px)
            for (i in 0 until n) {
                val a = (px[i * 3 + 1].toInt() and 0xff) - 128.0; val bb = (px[i * 3 + 2].toInt() and 0xff) - 128.0
                ch[i] = sqrt(a * a + bb * bb).toFloat(); lum[i] = px[i * 3]; ca[i] = a.toFloat(); cb[i] = bb.toFloat()
            }
            lab.release()
        }
        fun dark(i: Int) = (lum[i].toInt() and 0xff) < DARK_L
        val hw = ByteArray(n); handwriting.get(0, 0, hw)
        val pr = ByteArray(n); print.get(0, 0, pr)
        val ov = ByteArray(n); overlap.get(0, 0, ov)
        val pure = BooleanArray(n) { pr[it].toInt() != 0 && hw[it].toInt() == 0 }
        val cPrint = median(ch, n) { pure[it] && dark(it) } ?: return
        val lim = (cPrint + 10.0).toFloat()
        // pen strokes (handwriting pieces): coloured when most of their dark ink is clearly coloured
        // — a red tick on a page otherwise written in black pen counts as much as a page in red
        val strokeLab = IntArray(n); val colouredStroke: BooleanArray
        var strokeA = DoubleArray(0); var strokeB = DoubleArray(0)   // each stroke's pen colour (a, b sums)
        run {
            val m = Mat(h, w, CvType.CV_8U); m.put(0, 0, ByteArray(n) { if (hw[it].toInt() != 0) 1 else 0 })
            val lb = Mat(); val k = Imgproc.connectedComponents(m, lb, 8, CvType.CV_32S)
            lb.get(0, 0, strokeLab); m.release(); lb.release()
            val tot = IntArray(k); val col = IntArray(k); strokeA = DoubleArray(k); strokeB = DoubleArray(k)
            for (i in 0 until n) {
                val l = strokeLab[i]; if (l == 0 || !dark(i)) continue
                tot[l]++; if (ch[i] > lim + 6) { col[l]++; strokeA[l] += ca[i]; strokeB[l] += cb[i] }
            }
            colouredStroke = BooleanArray(k) { it > 0 && col[it] >= 10 && col[it] * 2 >= tot[it] }
        }
        val strokes = colouredStroke.count { it }
        report = String.format(java.util.Locale.US, "colour split: print chroma %.1f, %d coloured pen strokes", cPrint, strokes)
        if (strokes == 0) { report += "\n"; return }

        // text height: median height of the printed pieces
        val textH: Double
        val letters = ArrayList<IntArray>()   // printed letters' boxes (x, y, w, h)
        run {
            val m = Mat(h, w, CvType.CV_8U); m.put(0, 0, ByteArray(n) { if (pure[it]) 1 else 0 })
            val lb = Mat(); val st = Mat(); val ce = Mat()
            val k = Imgproc.connectedComponentsWithStats(m, lb, st, ce, 8, CvType.CV_32S)
            val sa = IntArray(k * 5); st.get(0, 0, sa); listOf(m, lb, st, ce).forEach { it.release() }
            val hs = ArrayList<Int>()
            for (l in 1 until k) if (sa[l * 5 + 4] >= 20 && sa[l * 5 + 3] < h / 20) hs.add(sa[l * 5 + 3])
            hs.sort(); textH = if (hs.isEmpty()) 20.0 else hs[hs.size / 2].toDouble()
            for (l in 1 until k) if (sa[l * 5 + 4] >= 8 && sa[l * 5 + 3] <= 1.6 * textH)
                letters.add(intArrayOf(sa[l * 5], sa[l * 5 + 1], sa[l * 5 + 2], sa[l * 5 + 3]))
        }
        // printed text within 0.3 text height
        val nearPrint = ByteArray(n)
        run {
            val m = Mat(h, w, CvType.CV_8U); m.put(0, 0, ByteArray(n) { if (pure[it]) 1 else 0 })
            val r = (0.3 * textH).toInt() or 1
            val d = Mat(); Imgproc.dilate(m, d, Mat.ones(r, r, CvType.CV_8U)); d.get(0, 0, nearPrint)
            m.release(); d.release()
        }
        // dark neutral pieces of the handwriting layer
        val neutral = Mat(h, w, CvType.CV_8U)
        neutral.put(0, 0, ByteArray(n) { if (colouredStroke[strokeLab[it]] && dark(it) && ch[it] <= lim) 1 else 0 })
        val back = BooleanArray(n)
        var pieces = 0
        run {
            val lb = Mat(); val st = Mat(); val ce = Mat()
            val k = Imgproc.connectedComponentsWithStats(neutral, lb, st, ce, 8, CvType.CV_32S)
            val sa = IntArray(k * 5); st.get(0, 0, sa)
            val la = IntArray(n); lb.get(0, 0, la); listOf(neutral, st, ce).forEach { it.release() }
            val font = FontProfile.of(pure, w, h)
            val near = BooleanArray(k); val sum = DoubleArray(k)
            for (i in 0 until n) { val l = la[i]; if (l == 0) continue; sum[l] += ch[i]; if (nearPrint[i].toInt() != 0) near[l] = true }
            // the piece's faint tint along its pen's colour: a deep purple core is dull but still
            // leans purple, the way the pen does; black print leans nowhere
            val lean = DoubleArray(k); val owner = IntArray(k)
            for (i in 0 until n) { val l = la[i]; if (l != 0 && owner[l] == 0) owner[l] = strokeLab[i] }
            for (i in 0 until n) {
                val l = la[i]; if (l == 0) continue
                val o = owner[l]; val da = strokeA[o]; val db = strokeB[o]; val norm = sqrt(da * da + db * db)
                if (norm > 0) lean[l] += (ca[i] * da + cb[i] * db) / norm
            }
            // the piece's soft edge: a dark coloured pen (deep purple) has a near-neutral core but
            // its anti-aliased edge shows the colour; black print's edge stays grey
            val edgeHist = Array(k) { IntArray(64) }
            for (y in 0 until h) for (x in 0 until w) {
                val i = y * w + x
                if (la[i] != 0 || dark(i) || (lum[i].toInt() and 0xff) > 200) continue
                var l = 0
                for (dy in -1..1) for (dx in -1..1) { val xx = x + dx; val yy = y + dy; if (xx in 0 until w && yy in 0 until h && la[yy * w + xx] != 0) l = la[yy * w + xx] }
                if (l != 0) edgeHist[l][min(63, ch[i].toInt())]++     // (no edge to read: not shown neutral)
            }
            fun edgeMedian(l: Int): Int { val hh = edgeHist[l]; val t = hh.sum(); if (t < 4) return 99; var acc = 0; for (b in hh.indices) { acc += hh[b]; if (acc * 2 >= t) return b }; return 0 }
            val ok = BooleanArray(k)
            for (l in 1 until k) {
                val bw = sa[l * 5 + 2]; val bh = sa[l * 5 + 3]; val a = sa[l * 5 + 4]
                if (a < max(12.0, 0.02 * textH * textH) || max(bw, bh) < 0.25 * textH || bh > 1.6 * textH) continue
                if (!near[l]) continue
                if (sum[l] / a > 0.8 * lim) continue      // neutral throughout, not a dark bit of the pen
                if (edgeMedian(l) > lim) continue         // and neutral at its edge: not deep coloured pen
                if (lean[l] / a > 3.0) continue            // and not tinted the pen's way
                // colour only says "not this pen": a black pen circle or word fused with a red tick is
                // neutral too (and the model takes the struck letters for pen as well). A printed
                // letter sits in its text line: level with the printed letters beside it, no taller
                // (or it is a letter of the page's font: its exact shape is printed elsewhere)
                val own = Mat(); org.opencv.core.Core.compare(lb.submat(org.opencv.core.Rect(sa[l * 5], sa[l * 5 + 1], bw, bh)), org.opencv.core.Scalar(l.toDouble()), own, org.opencv.core.Core.CMP_EQ)
                val letter = font.isPrintLetter(sa[l * 5], sa[l * 5 + 1], bw, bh, own); own.release()
                if (!letter) continue
                ok[l] = true; pieces++
            }
            for (i in 0 until n) if (ok[la[i]]) back[i] = true
            lb.release()
        }
        // with their soft rim: light neutral handwriting pixels next to them
        repeat(2) {
            val grow = BooleanArray(n)
            for (y in 0 until h) for (x in 0 until w) {
                val i = y * w + x
                if (back[i] || !colouredStroke[strokeLab[i]] || dark(i) || ch[i] > lim + 4) continue
                var touch = false
                for (dy in -1..1) for (dx in -1..1) {
                    val xx = x + dx; val yy = y + dy
                    if (xx in 0 until w && yy in 0 until h && back[yy * w + xx]) touch = true
                }
                if (touch) grow[i] = true
            }
            for (i in 0 until n) if (grow[i]) back[i] = true
        }
        val on = 255.toByte()
        var backPx = 0; var penOv = 0
        for (i in 0 until n) {
            if (back[i]) { hw[i] = 0; pr[i] = on; ov[i] = 0; backPx++ }
            else if (ov[i].toInt() != 0 && ch[i] >= lim + 6) { ov[i] = 0; pr[i] = 0; penOv++ }
        }
        handwriting.put(0, 0, hw); print.put(0, 0, pr); overlap.put(0, 0, ov)
        report += ", $pieces print pieces back ($backPx px), $penOv pen-coloured overlap px dropped\n"
    }

    /** Whether a piece (x, y, w, h) sits in the line of the printed [letters] beside it. */
    internal fun inTextLine(x: Int, y: Int, w: Int, h: Int, letters: List<IntArray>, textH: Double): Boolean {
        // a flat stroke longer than a letter is a pen underline or dash, not a printed letter
        if (h < 0.3 * textH && w > 0.8 * textH) return false
        val cx = x + w / 2.0; val cy = y + h / 2.0
        val line = letters.filter {
            val dx = kotlin.math.abs(it[0] + it[2] / 2.0 - cx)
            dx > 0 && dx < 3 * textH && kotlin.math.abs(it[1] + it[3] / 2.0 - cy) < 0.6 * textH
        }
        if (line.size < 2) return false
        val tops = line.map { it[1] }.sorted(); val bots = line.map { it[1] + it[3] }.sorted()
        val top = tops[tops.size / 2]; val bot = bots[bots.size / 2]; val tallest = line.maxOf { it[3] }
        return y >= top - 0.35 * textH && y + h <= bot + 0.45 * textH && h <= 1.15 * tallest
    }

    /** Median of [v] over the pixels [sel] picks (a histogram at 0.5 steps), or null when under 500. */
    private inline fun median(v: FloatArray, n: Int, sel: (Int) -> Boolean): Double? {
        val hist = IntArray(512); var cnt = 0
        for (i in 0 until n) if (sel(i)) { hist[min(511, (v[i] * 2).toInt())]++; cnt++ }
        if (cnt < 500) return null
        var acc = 0
        for (b in hist.indices) { acc += hist[b]; if (acc * 2 >= cnt) return b / 2.0 }
        return null
    }
}
