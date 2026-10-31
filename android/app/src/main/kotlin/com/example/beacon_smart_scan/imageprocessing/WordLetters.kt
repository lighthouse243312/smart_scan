package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Printed letters inside a printed word that the steps before took as handwriting ("Be|ca|use" next to
 * a pen loop, "6 o'clock" under a pen line), with no pen mark needed beside them ([FontVote] wants one):
 *  - a run of dark neutral letter-sized pieces, each mostly handwriting, a twin of the page's printed
 *    font (> 0.92) and level with the text line (ascenders allowed 0.45 text heights);
 *  - print right before and right after the run (within 1.2 text heights), and that print outweighs
 *    3 to 1 the other handwriting there (pen marks bigger than a letter left out);
 *  - the pen around the run keeps its rim: pixels within 1 px of other handwriting stay handwriting.
 * Runs last, on the mask StrikeExplain leaves.
 * Measured on 67 labelled pages, phone pipeline at 1600 px: handwriting recall 97.64357 kept,
 * precision 94.12253 -> 94.17728%, print kept 99.310454 -> 99.315440%, no page worse.
 * Mirrors WordLetters in ios/Runner/WordLetters.hpp.
 */
object WordLetters {
    @JvmStatic var enabled = true
    @JvmStatic var report = ""

    private const val TWIN = 0.92f
    private const val UP = 0.45
    private const val RATIO = 3.0

    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat) {
        report = ""
        if (!enabled) return
        val t0 = System.currentTimeMillis()
        val w = src.cols(); val h = src.rows(); val n = w * h
        // dark ink and its colour, as FontVote measures them
        val inkM = Mat()
        run {
            val g = Mat(); val bg = Mat()
            Imgproc.cvtColor(src, g, Imgproc.COLOR_BGR2GRAY)
            Imgproc.morphologyEx(g, bg, Imgproc.MORPH_CLOSE, Mat.ones(25, 25, CvType.CV_8U))
            Core.subtract(bg, g, g)
            Imgproc.threshold(g, inkM, 40.0, 255.0, Imgproc.THRESH_BINARY)
            g.release(); bg.release()
        }
        val ch = FloatArray(n)
        run {
            val lab = Mat(); Imgproc.cvtColor(src, lab, Imgproc.COLOR_BGR2Lab)
            val px = ByteArray(n * 3); lab.get(0, 0, px); lab.release()
            val c = FloatArray(n) {
                val a = (px[it * 3 + 1].toInt() and 0xff) - 128.0; val b = (px[it * 3 + 2].toInt() and 0xff) - 128.0
                sqrt(a * a + b * b).toFloat()
            }
            val chroma = Mat(h, w, CvType.CV_32F); chroma.put(0, 0, c)
            Imgproc.blur(chroma, chroma, org.opencv.core.Size(3.0, 3.0))
            chroma.get(0, 0, ch); chroma.release()
        }
        val ink = ByteArray(n); inkM.get(0, 0, ink)
        val rl = ByteArray(n)
        run {
            val len = max(30, max(w, h) / 40)
            val hR = Mat(); val vR = Mat(); val rules = Mat()
            Imgproc.morphologyEx(inkM, hR, Imgproc.MORPH_OPEN, Mat.ones(1, len, CvType.CV_8U))
            Imgproc.morphologyEx(inkM, vR, Imgproc.MORPH_OPEN, Mat.ones(len, 1, CvType.CV_8U))
            Core.bitwise_or(hR, vR, rules); Imgproc.dilate(rules, rules, Mat.ones(3, 3, CvType.CV_8U))
            rules.get(0, 0, rl); listOf(hR, vR, rules).forEach { it.release() }
        }
        inkM.release()
        val hw = ByteArray(n); handwriting.get(0, 0, hw)
        val pr = ByteArray(n); print.get(0, 0, pr)
        val ov = ByteArray(n); overlap.get(0, 0, ov)
        fun on(b: ByteArray, i: Int) = b[i].toInt() != 0
        val pure = BooleanArray(n) { on(pr, it) && !on(hw, it) && on(ink, it) }
        val font = FontProfile.of(BooleanArray(n) { pure[it] && !on(rl, it) }, w, h)
        val th = font.textH
        // handwriting pieces bigger than a letter (loops, ticks, lines)
        val marks = BooleanArray(n)
        run {
            val lb = Mat(); val st = Mat(); val ce = Mat()
            val k = Imgproc.connectedComponentsWithStats(handwriting, lb, st, ce, 8, CvType.CV_32S)
            val sa = IntArray(k * 5); st.get(0, 0, sa)
            val big = BooleanArray(k) { it > 0 && max(sa[it * 5 + 2], sa[it * 5 + 3]) > 2.5 * th }
            val la = IntArray(n); lb.get(0, 0, la)
            for (i in 0 until n) marks[i] = big[la[i]]
            listOf(lb, st, ce).forEach { it.release() }
        }
        // the pieces: dark neutral ink off the rules
        val pm = Mat(h, w, CvType.CV_8U)
        pm.put(0, 0, ByteArray(n) { if (on(ink, it) && ch[it] < 8f && !on(rl, it)) 1 else 0 })
        val lb = Mat(); val st = Mat(); val ce = Mat()
        val k = Imgproc.connectedComponentsWithStats(pm, lb, st, ce, 8, CvType.CV_32S)
        val sa = IntArray(k * 5); st.get(0, 0, sa)
        val la = IntArray(n); lb.get(0, 0, la)
        val cnt = IntArray(k); val hwc = IntArray(k)
        for (i in 0 until n) { val l = la[i]; if (l > 0) { cnt[l]++; if (on(hw, i)) hwc[l]++ } }
        // candidates: letter-sized handwriting pieces shaped and placed like the page's printed letters
        val cand = ArrayList<Int>()
        for (l in 1 until k) {
            val x = sa[l * 5]; val y = sa[l * 5 + 1]; val bw = sa[l * 5 + 2]; val bh = sa[l * 5 + 3]; val a = sa[l * 5 + 4]
            if (a < 12 || hwc[l] * 2 <= cnt[l] || bh > 1.6 * th || bw > 2.5 * th || bh < 0.35 * th) continue
            val sub = lb.submat(Rect(x, y, bw, bh)); val own = Mat()
            Core.compare(sub, Scalar(l.toDouble()), own, Core.CMP_EQ)
            val ok = font.twinScore(own) > TWIN && font.inTextLine(x, y, bw, bh, UP)
            sub.release(); own.release()
            if (ok) cand.add(l)
        }
        val isCand = BooleanArray(k); for (l in cand) isCand[l] = true
        // other handwriting: neither a candidate nor a mark; the pen's rim: 1 px round any non-candidate handwriting
        val rim = ByteArray(n)
        run {
            val m = Mat(h, w, CvType.CV_8U)
            m.put(0, 0, ByteArray(n) { if (on(hw, it) && on(ink, it) && !isCand[la[it]]) 1 else 0 })
            Imgproc.dilate(m, m, Mat.ones(3, 3, CvType.CV_8U)); m.get(0, 0, rim); m.release()
        }
        fun other(i: Int) = on(hw, i) && on(ink, i) && !isCand[la[i]] && !marks[i]
        // runs of candidates along the line, gaps under 0.6 text heights
        cand.sortWith(compareBy({ sa[it * 5] }, { it }))
        val used = BooleanArray(k)
        var runs = 0; var px = 0
        for (c in cand) {
            if (used[c]) continue
            val run = arrayListOf(c); used[c] = true
            val cy = sa[c * 5 + 1] + sa[c * 5 + 3] / 2.0
            while (true) {
                val x1 = run.maxOf { sa[it * 5] + sa[it * 5 + 2] }
                val next = cand.firstOrNull { !used[it] && sa[it * 5] - x1 >= 0 && sa[it * 5] - x1 < 0.6 * th &&
                    abs(sa[it * 5 + 1] + sa[it * 5 + 3] / 2.0 - cy) < 0.5 * th } ?: break
                run.add(next); used[next] = true
            }
            val x0 = run.minOf { sa[it * 5] }; val x1 = run.maxOf { sa[it * 5] + sa[it * 5 + 2] }
            val y0 = run.minOf { sa[it * 5 + 1] }; val y1 = run.maxOf { sa[it * 5 + 1] + sa[it * 5 + 3] }
            val bx0 = max(0, x0 - (1.2 * th).toInt()); val bx1 = min(w, x1 + (1.2 * th).toInt())
            var left = 0; var right = 0; var pen = 0
            for (yy in y0 until y1) for (xx in bx0 until bx1) {
                val i = yy * w + xx
                if (xx < x0 && pure[i]) left++
                if (xx >= x1 && pure[i]) right++
                if (other(i)) pen++
            }
            val need = 0.3 * th * th / 4
            if (left <= need || right <= need || left + right <= RATIO * pen) continue
            for (l in run) {
                val x = sa[l * 5]; val y = sa[l * 5 + 1]; val bw = sa[l * 5 + 2]; val bh = sa[l * 5 + 3]
                for (yy in y until y + bh) for (xx in x until x + bw) {
                    val i = yy * w + xx
                    if (la[i] == l && !on(rim, i)) { hw[i] = 0; pr[i] = 255.toByte(); ov[i] = 0; px++ }
                }
            }
            runs++
        }
        handwriting.put(0, 0, hw); print.put(0, 0, pr); overlap.put(0, 0, ov)
        listOf(pm, lb, st, ce).forEach { it.release() }
        report = "wordletters: text %.0f px, candidates %d, runs restored %d (%d px), %d ms\n".format(
            th, cand.size, runs, px, System.currentTimeMillis() - t0)
    }
}
