package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * A black / pencil line struck through printed words: colour cannot tell the pen from the print, so the
 * page's own printed font does. Straight runs of ink longer than a letter are the candidate lines; the
 * page's repeated printed letters (the bank) are matched over each line's window, judged only off the
 * pen, and the ink no letter explains is the pen. A line is taken for a strike only when:
 *  - it is not a printed rule or frame edge (long level ink, or ink running on past its ends), not an
 *    arc (a clock face), not in a picture or bold print, not coloured (the colour steps own that);
 *  - it runs through the bodies of print letters standing on one baseline, above that baseline (an
 *    underline runs below it);
 *  - the pen shows along its length, and in open paper between or beyond the letters.
 * Print beside an accepted line that a letter explains goes back to print; print the pen crosses stays
 * under the pen (erased and redrawn from the overlap).
 * Runs on the working page as it comes (long side [WORK] px). On the phone, 67 labelled pages (labels
 * repaired, eye-confirmed strikes relabelled): handwriting recall 97.631 -> 97.644, precision 94.144 ->
 * 94.145, print kept 99.31320 -> 99.31324%; no page worse.
 * Prototype: ml/session_tools/sx.py (explain) and sxeval.py (variant sxd).
 */
object StrikeExplain {
    @JvmStatic var enabled = true
    @JvmStatic var report = ""
    private var info = ""
    /** Harness only: write the work-scale image and print mask the step sees to <dump>_sximg/_sxpm.png. */
    @JvmStatic var dump: String? = null
    /** Harness only: switch the line rules apart (bits: 1 shy, 2 short, 4 hang, 8 whole). */
    @JvmStatic var parts = 15
    private const val WORK = WorkingSize.LONG_SIDE
    /** Shortest candidate line, in text heights (a strike over a short word: "is", "a"). */
    private const val MIN_LEN = 1.6
    /** A strike the steps before already hold this much of as pen: only its ends and bends are taken. */
    private const val HWX = 0.7
    /** How far past its straight run a strike's own ink is followed, in text heights. */
    private const val EXT = 1.0
    /** Past its ends a strike high in the letters' bodies may cross this many text heights of a letter's stem. */
    private const val STEM = 0.3
    /** A strike's end flick: within this many text heights of the end... */
    private const val HOOK = 0.8
    /** ...and no taller than this. */
    private const val HOOK_H = 0.6
    /**
     * On a printed line a strike was accepted on, another the writer drew at the same height (within this
     * many text heights of it, over letters on the same baseline) is a strike too, though too short to
     * show in open paper ("is", "a" struck through).
     */
    private const val PEER = 0.5
    /** ...through the letters' body: no higher above the baseline than this many text heights (an "f"'s or
     * "t"'s crossbar runs at the small letters' top, joined into a level run in "off", "tt"). */
    private const val BODY = 0.75
    /** The strikes' line rules (above, and the ink hanging below a struck line) hold only on a line of
     * text: print standing on its baseline this many text heights wide in all (struck words count, their
     * letters run together), within [ROW] text heights of the strike. */
    private const val ROW_WIDTH = 6.0
    private const val ROW = 15.0
    /** Open paper beside the pen: no other print stroke within this many text heights of the line. */
    @JvmStatic var GB = 0.5

    /**
     * Below a struck printed line: ink hanging under the letters' feet that no letter of the font hangs there
     * (the tail of a "g", "y", "p") is the writer's — a tick down from the strike, a loop under a word.
     * [lines]: the accepted strikes' height, baseline and window columns; [rules]: printed rules (left alone).
     */
    private fun hanging(lines: List<DoubleArray>, th: Int, W: Int, H: Int, ink: ByteArray, rules: ByteArray, printMask: BooleanArray, glyphs: List<Glyph>, wbank: Double, xTop: (Double) -> Double?, pen: BooleanArray, hang: BooleanArray) {
        if (lines.isEmpty()) return
        val tol = max(2.0, 0.12 * th)
        // one printed line: the strikes on one baseline, across the columns their windows span
        val rows = ArrayList<DoubleArray>()
        for (l in lines.sortedBy { it[1] }) {
            val r = rows.lastOrNull()
            if (r != null && abs(l[1] - r[0]) <= tol) { r[1] = min(r[1], l[2]); r[2] = max(r[2], l[3]) }
            else rows.add(doubleArrayOf(l[1], l[2], l[3]))
        }
        fun inkAt(y: Int, x: Int) = y in 0 until H && x in 0 until W && ink[y * W + x].toInt() != 0
        // ink with a pixel of slack, for the letters fitted over the pieces
        val inkD = ByteArray(W * H)
        run {
            val m = Mat(H, W, CvType.CV_8U); m.put(0, 0, ink)
            Imgproc.dilate(m, m, Mat.ones(3, 3, CvType.CV_8U)); m.get(0, 0, inkD); m.release()
        }
        fun near(y: Int, x: Int) = y in 0 until H && x in 0 until W && inkD[y * W + x].toInt() != 0
        fun free(y: Int, x: Int) = inkAt(y, x) && rules[y * W + x].toInt() == 0
        for (r in rows) {
            val base = Math.round(r[0]).toInt(); val xa = max(0, r[1].toInt()); val xb = min(W, r[2].toInt())
            val y0 = base + max(2, Math.round(0.15 * th).toInt()) + 1; val y1 = min(H, base + Math.round(1.4 * th).toInt())
            val seen = HashSet<Int>()
            for (y in y0 until y1) for (x in xa until xb) {
                val i0 = y * W + x
                // under the feet a letter fitted there is no witness (a stem fits a tick): the tail test is
                if (!free(y, x) || !seen.add(i0)) continue
                // the hanging piece: ink below the feet, off the printed rules
                val comp = ArrayList<Int>(); val q = ArrayDeque<Int>(); q.add(i0)
                while (q.isNotEmpty()) {
                    val i = q.removeFirst(); comp.add(i); val cy = i / W; val cx = i % W
                    for (dy in -1..1) for (dx in -1..1) {
                        val yy = cy + dy; val xx = cx + dx
                        if (yy < y0 || yy >= y1 || xx < xa || xx >= xb || !free(yy, xx)) continue
                        val j = yy * W + xx
                        if (seen.add(j)) q.add(j)
                    }
                }
                val deep = comp.maxOf { it / W } - base
                // ...hanging from this line's letters, not the next line's tops
                if (comp.minOf { it / W } > y0) continue
                // a comma or a full stop's speck: too small to tell
                if (comp.size < 0.4 * th || deep < 0.3 * th) continue
                // a tailed letter: its top at the small letters' top on this line (measured; a "/" hanging below
                // the line stands as tall as the capitals, an "ro" with a flick down is a "p" set too low), its
                // tail on this piece; what it holds of the
                // piece is print, the rest the pen's (a tick, or a line run into a "g"'s tail)
                val cx0 = comp.minOf { it % W }; val cx1 = comp.maxOf { it % W }
                val xt = xTop(r[0])
                val xt0 = if (xt != null) Math.round(xt).toInt() - 1 else base - Math.round(1.15 * th).toInt()
                val xt1 = if (xt != null) Math.round(xt).toInt() + 1 else base - Math.round(0.75 * th).toInt()
                // (of the letters reaching the piece's foot when any does: a "y" before an "a" holding more of it)
                val foot = comp.maxOf { it / W }
                var best: BooleanArray? = null; var bestN = 0; var bestLow = 0
                for (g in glyphs) {
                    // (tailed letters are wide; a stem set low fits any flick)
                    if (g.h < 1.2 * th || g.w < 0.4 * th) continue
                    for (gy in xt0..xt1) {
                        if (gy + g.last < y0 || gy + g.last > y1 + 1) continue
                        for (gx in cx0 - g.w + 1..cx1) {
                            var miss = 0; val most = 0.05 * g.n
                            run fit@{
                                for (rr in 0 until g.h) for (cc in 0 until g.w)
                                    if (g.bits[rr * g.w + cc] && !near(gy + rr, gx + cc) && ++miss > most) return@fit
                            }
                            if (miss > most) continue
                            // ...its bowls open: no print inside the letter (a pen stroke through it is no matter)
                            var inside = 0
                            for (rr in 0 until g.h) for (cc in 0 until g.w) if (g.ring[rr * g.w + cc]) {
                                val yy = gy + rr; val xx = gx + cc
                                if (inkAt(yy, xx) && printMask[yy * W + xx] && !pen[yy * W + xx]) inside++
                            }
                            if (inside > 0.1 * g.ringN) continue
                            // ...its body on print, not on the pen (an "r" a strike and a flick run into is no "p")
                            var body = 0; var onP = 0
                            for (rr in 0 until g.h) for (cc in 0 until g.w) {
                                val yy = gy + rr; val xx = gx + cc
                                if (!g.bits[rr * g.w + cc] || yy >= y0) continue
                                body++
                                var pr = false
                                for (dy in -1..1) for (dx in -1..1) { val y2 = yy + dy; val x2 = xx + dx
                                    if (inkAt(y2, x2) && printMask[y2 * W + x2] && !pen[y2 * W + x2]) pr = true }
                                if (pr) onP++
                            }
                            if (onP < 0.8 * body) continue
                            val held = BooleanArray(comp.size); var n = 0
                            for ((k, i) in comp.withIndex()) { val yy = i / W - gy; val xx = i % W - gx
                                for (dy in -1..1) for (dx in -1..1) { val r2 = yy + dy; val c2 = xx + dx
                                    if (r2 in 0 until g.h && c2 in 0 until g.w && g.bits[r2 * g.w + c2]) held[k] = true }
                                if (held[k]) n++ }
                            val reach = gy + g.last >= foot - 1; val had = bestLow >= foot - 1
                            if ((reach && !had) || (reach == had && n > bestN)) { bestN = n; best = held; bestLow = gy + g.last }
                        }
                    }
                }
                // ...a letter's tail stops at its own foot: ink running on deeper is no tail of it, and the piece is
                // the pen's (a flick from an "r" an "ro" set as a "p" would half hold) — where the line's small
                // letters' top is measured (the letters set at it); with it guessed, only what no letter holds
                if (best != null && xt != null && foot > bestLow + 1) best = null
                val rest = comp.filterIndexed { k, _ -> best == null || !best[k] }
                // (with the line's letters' top guessed, the tail test is loose: only a sizeable rest is the pen's)
                if (rest.size < (if (xt != null) 0.4 else 1.0) * th || rest.maxOf { it / W } - base < 0.3 * th) continue
                // a hand line is as thin as the body font; a bold letter's tail the bank lacks is not
                val rx0 = rest.minOf { it % W }; val ry0 = rest.minOf { it / W }
                val rm = Mat.zeros(rest.maxOf { it / W } - ry0 + 1, rest.maxOf { it % W } - rx0 + 1, CvType.CV_8U)
                for (i in rest) rm.put(i / W - ry0, i % W - rx0, byteArrayOf(1))
                val wd = awidth(rm); rm.release()
                if (wd > 1.25 * wbank) continue
                for (i in rest) { pen[i] = true; hang[i] = true }
                // ...and on up to the letters' feet: nothing printed hangs below the line but a tailed letter's
                // tail, so the flick's start under the feet goes too
                val held = HashSet<Int>(); if (best != null) comp.forEachIndexed { k, i -> if (best[k]) held.add(i) }
                val up = ArrayDeque<Int>(rest)
                while (up.isNotEmpty()) {
                    val i = up.removeFirst(); val cy = i / W; val cx = i % W
                    for (dy in -1..0) for (dx in -1..1) {
                        val yy = cy + dy; val xx = cx + dx
                        if (yy <= base || yy >= y0 || !free(yy, xx)) continue
                        val j = yy * W + xx
                        if (pen[j] || j in held) continue
                        pen[j] = true; hang[j] = true; up.add(j)
                    }
                }
            }
        }
    }

    private class Glyph(val w: Int, val h: Int, val t: Mat, val r: Mat, val n: Double, val last: Int, val bits: BooleanArray) {
        val ring = FloatArray(w * h).also { r.get(0, 0, it) }.map { it > 0f }.toBooleanArray()
        val ringN = max(1, ring.count { it })
        /** Whether the letter closes round a hole (an "e", an "o", an "a"; not an "n" or a "c"). */
        val closed: Boolean = run {
            val seen = BooleanArray(w * h); val q = ArrayDeque<Int>()
            for (i in 0 until w * h) { val r = i / w; val c = i % w
                if ((r == 0 || c == 0 || r == h - 1 || c == w - 1) && !bits[i]) { seen[i] = true; q.add(i) } }
            while (q.isNotEmpty()) { val i = q.removeFirst(); val r = i / w; val c = i % w
                for ((dr, dc) in listOf(-1 to 0, 1 to 0, 0 to -1, 0 to 1)) { val r2 = r + dr; val c2 = c + dc
                    if (r2 !in 0 until h || c2 !in 0 until w) continue
                    val j = r2 * w + c2; if (!bits[j] && !seen[j]) { seen[j] = true; q.add(j) } } }
            (0 until w * h).count { !bits[it] && !seen[it] } >= 2
        }
    }
    private class Hit(val sc: Double, val n: Double, val x: Int, val y: Int, val g: Int, val onpen: Double, val exact: Double, val offn: Double)

    /**
     * Returns the strikes it found (the pen of each, at the page's size) for the mask file's strike layer,
     * so the eraser does not take a level strike for a printed rule to re-join; null when none.
     */
    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat): Mat? {
        report = ""
        if (!enabled) return null
        val t0 = System.currentTimeMillis()
        val w0 = src.cols(); val h0 = src.rows()
        val s = min(1.0, WORK.toDouble() / max(w0, h0))
        val img = Mat(); val pm = Mat()
        run {
            // print as the mask file has it (both print layers), off the pen
            val p = Mat(); val under = Mat()
            HandwritingMask.printLayers(handwriting, print, overlap, p, under)
            Core.bitwise_or(p, under, p); under.release()
            val nh = Mat(); Core.bitwise_not(handwriting, nh); Core.bitwise_and(p, nh, p); nh.release()
            if (s < 1.0) {
                val sz = Size((w0 * s).roundToInt().toDouble(), (h0 * s).roundToInt().toDouble())
                Imgproc.resize(src, img, sz, 0.0, 0.0, Imgproc.INTER_AREA)
                Imgproc.resize(p, pm, sz, 0.0, 0.0, Imgproc.INTER_NEAREST)
            } else { src.copyTo(img); p.copyTo(pm) }
            p.release()
        }
        dump?.let { org.opencv.imgcodecs.Imgcodecs.imwrite("${it}_sximg.png", img); org.opencv.imgcodecs.Imgcodecs.imwrite("${it}_sxpm.png", pm) }
        val w = img.cols(); val h = img.rows(); val n = w * h
        val pmB = ByteArray(n); pm.get(0, 0, pmB); pm.release()
        val printMask = BooleanArray(n) { pmB[it].toInt() != 0 }
        info = ""
        val out = explain(img, printMask)
        img.release()
        if (out == null) { report = "strikeexplain: no font\n"; return null }
        val pen = out[0]; val cov = out[1]; val lines = out[2]; val und = out[3]; val gp = out[4]; val rest = out[5]; val hang = out[6]; val paint = out[7]
        // pen in; print beside an accepted line back to print (not where the pen crosses it)
        val add = Mat(h, w, CvType.CV_8U); add.put(0, 0, ByteArray(n) { if (pen[it]) 1 else 0 })
        val near = Mat(); Imgproc.dilate(add, near, Mat.ones(7, 7, CvType.CV_8U))
        val lm = Mat(h, w, CvType.CV_8U); lm.put(0, 0, ByteArray(n) { if (lines[it]) 1 else 0 })
        Imgproc.dilate(lm, lm, Mat.ones(3, 3, CvType.CV_8U))
        val nb = ByteArray(n); near.get(0, 0, nb); val lb = ByteArray(n); lm.get(0, 0, lb)
        val rm = Mat(h, w, CvType.CV_8U)
        // (a letter only its line's baseline shows as print: back whatever pen the other lines took there)
        rm.put(0, 0, ByteArray(n) { if (rest[it] || (cov[it] && nb[it].toInt() != 0 && !pen[it] && lb[it].toInt() == 0)) 1 else 0 })
        // the letter's own strokes where the pen crosses them (an "e"'s crossbar the strike runs along):
        // print under the pen, redrawn after the erase at the print's weight
        val un = Mat(h, w, CvType.CV_8U)
        un.put(0, 0, ByteArray(n) { if (paint[it]) 3 else if (und[it] && !pen[it]) 1 else if (gp[it]) 2 else 0 })
        // ink hanging below a struck line: pen with its soft rim (a grey scan's fringe the print layer took)
        // (not into a fitted letter: the one it hangs from)
        val hg = Mat(h, w, CvType.CV_8U)
        hg.put(0, 0, ByteArray(n) { i -> val y = i / w; val x = i % w
            var on = hang[i]
            if (!on && !cov[i]) for (dy in -1..1) for (dx in -1..1) { val yy = y + dy; val xx = x + dx
                if (yy in 0 until h && xx in 0 until w && hang[yy * w + xx]) on = true }
            if (on) 1 else 0 })
        val addF = Mat(); val rmF = Mat(); val unF = Mat(); val hgF = Mat()
        if (s < 1.0) {
            val sz = Size(w0.toDouble(), h0.toDouble())
            Imgproc.resize(add, addF, sz, 0.0, 0.0, Imgproc.INTER_NEAREST)
            Imgproc.resize(rm, rmF, sz, 0.0, 0.0, Imgproc.INTER_NEAREST)
            Imgproc.resize(un, unF, sz, 0.0, 0.0, Imgproc.INTER_NEAREST)
            Imgproc.resize(hg, hgF, sz, 0.0, 0.0, Imgproc.INTER_NEAREST)
        } else { add.copyTo(addF); rm.copyTo(rmF); un.copyTo(unF); hg.copyTo(hgF) }
        listOf(add, near, lm, rm, un, hg).forEach { it.release() }
        val N = w0 * h0
        val a = ByteArray(N); addF.get(0, 0, a); val r = ByteArray(N); rmF.get(0, 0, r); addF.release(); rmF.release()
        val u = ByteArray(N); unF.get(0, 0, u); unF.release()
        val hgB = ByteArray(N); hgF.get(0, 0, hgB); hgF.release()
        val hw = ByteArray(N); handwriting.get(0, 0, hw); val pr = ByteArray(N); print.get(0, 0, pr)
        val ov = ByteArray(N); overlap.get(0, 0, ov)
        var added = 0; var back = 0
        for (i in 0 until N) {
            if (a[i].toInt() != 0 && hw[i].toInt() == 0) { hw[i] = 255.toByte(); added++ }
            // no letter explains it: pen alone, not pen over print for the eraser to redraw
            if (u[i].toInt() == 3) { hw[i] = 255.toByte(); ov[i] = 255.toByte() }
            else if (a[i].toInt() != 0) ov[i] = 0
            else if (u[i].toInt() == 1 && hw[i].toInt() != 0) ov[i] = 255.toByte()
            else if (u[i].toInt() == 2) ov[i] = 0
            if (r[i].toInt() != 0 && hw[i].toInt() != 0) { hw[i] = 0; pr[i] = 255.toByte(); ov[i] = 0; back++ }
            if (hgB[i].toInt() != 0) { if (hw[i].toInt() == 0) added++; hw[i] = 255.toByte(); pr[i] = 0; ov[i] = 0 }
        }
        handwriting.put(0, 0, hw); print.put(0, 0, pr); overlap.put(0, 0, ov)
        report = "strikeexplain: %s, pen +%d px, print back %d px, %d ms\n".format(info, added, back, System.currentTimeMillis() - t0)
        if (a.none { it.toInt() != 0 }) return null
        return Mat(h0, w0, CvType.CV_8U).also { it.put(0, 0, ByteArray(N) { i -> if (a[i].toInt() != 0) 255.toByte() else 0 }) }
    }

    private fun median(v: DoubleArray): Double {
        if (v.isEmpty()) return 0.0
        val s = v.sortedArray(); val m = s.size / 2
        return if (s.size % 2 == 1) s[m] else (s[m - 1] + s[m]) / 2
    }

    private fun lineKernel(rows: Int, len: Int, deg: Double, c: Double, x0: Double): Mat {
        val k = Mat.zeros(rows, len + (if (rows == len + 2) 2 else 0), CvType.CV_8U)
        val t = tan(Math.toRadians(deg))
        for (x in 0 until len) k.put(Math.round(c + (x - x0) * t).toInt(), x, byteArrayOf(1))
        return k
    }

    private fun shape(m: Mat): FloatArray {
        val f = Mat(); m.convertTo(f, CvType.CV_32F); val r = Mat()
        Imgproc.resize(f, r, Size(16.0, 16.0), 0.0, 0.0, Imgproc.INTER_AREA)
        val v = FloatArray(256); r.get(0, 0, v); f.release(); r.release()
        var s = 0.0; for (x in v) s += x * x
        val nrm = (sqrt(s) + 1e-6).toFloat()
        for (i in v.indices) v[i] /= nrm
        return v
    }

    private fun dot(a: FloatArray, b: FloatArray): Float { var s = 0f; for (i in a.indices) s += a[i] * b[i]; return s }

    /** 2 x max distance to paper (the stroke's widest) and 2 x median along its ridge (its typical width). */
    private fun weights(m: Mat): Pair<Double, Double> {
        val p = Mat(); Core.copyMakeBorder(m, p, 1, 1, 1, 1, Core.BORDER_CONSTANT, Scalar(0.0))
        val dt = Mat(); Imgproc.distanceTransform(p, dt, org.opencv.geometry.Geometry.DIST_L2, 3)
        val dd = Mat(); Imgproc.dilate(dt, dd, Mat.ones(3, 3, CvType.CV_8U))
        val nn = p.rows() * p.cols()
        val a = FloatArray(nn); dt.get(0, 0, a); val b = FloatArray(nn); dd.get(0, 0, b); val pb = ByteArray(nn); p.get(0, 0, pb)
        var mx = 0f; val ridge = ArrayList<Double>()
        for (i in 0 until nn) { if (a[i] > mx) mx = a[i]; if (pb[i].toInt() != 0 && a[i] >= b[i]) ridge.add(a[i].toDouble()) }
        listOf(p, dt, dd).forEach { it.release() }
        return Pair(2.0 * mx, 2 * median(ridge.toDoubleArray()))
    }

    /** Stroke width as 2 x area / perimeter: steady where a distance map only gives a few values. */
    private fun awidth(m: Mat): Double {
        val p = Mat(); Core.copyMakeBorder(m, p, 1, 1, 1, 1, Core.BORDER_CONSTANT, Scalar(0.0))
        val area = Core.countNonZero(p).toDouble()
        val cs = ArrayList<MatOfPoint>(); Imgproc.findContours(p, cs, Mat(), Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_NONE)
        var per = 0.0
        for (c in cs) { val f = org.opencv.core.MatOfPoint2f(*c.toArray()); per += org.opencv.geometry.Geometry.arcLength(f, true); f.release(); c.release() }
        p.release()
        return 2 * area / max(1.0, per)
    }

    private fun match(img: Mat, t: Mat): Pair<FloatArray, Int> {
        val r = Mat(); Imgproc.matchTemplate(img, t, r, Imgproc.TM_CCORR)
        val a = FloatArray(r.rows() * r.cols()); r.get(0, 0, a); val c = r.cols(); r.release()
        return Pair(a, c)
    }

    private fun explain(img: Mat, printMask: BooleanArray): Array<BooleanArray>? {
        val W = img.cols(); val H = img.rows(); val N = W * H
        val inkM = Mat()
        run {
            val g = Mat(); val bg = Mat()
            Imgproc.cvtColor(img, g, Imgproc.COLOR_BGR2GRAY)
            Imgproc.morphologyEx(g, bg, Imgproc.MORPH_CLOSE, Mat.ones(25, 25, CvType.CV_8U))
            Core.subtract(bg, g, g)
            Imgproc.threshold(g, inkM, 60.0, 1.0, Imgproc.THRESH_BINARY)
            g.release(); bg.release()
        }
        val ink = ByteArray(N); inkM.get(0, 0, ink)
        fun inkAt(i: Int) = ink[i].toInt() != 0
        val lab = Mat(); val st = Mat(); val ce = Mat()
        val nc = Imgproc.connectedComponentsWithStats(inkM, lab, st, ce, 8, CvType.CV_32S)
        val sa = IntArray(nc * 5); st.get(0, 0, sa); st.release(); ce.release()
        val la = IntArray(N); lab.get(0, 0, la)
        val hs = (1 until nc).filter { sa[it * 5 + 4] >= 15 && sa[it * 5 + 3] < H / 20.0 }.map { sa[it * 5 + 3] }.sorted()
        if (hs.isEmpty()) { inkM.release(); lab.release(); return null }
        val th = hs[hs.size / 2]
        val L = Math.round(1.6 * th).toInt()
        // straight runs of ink longer than a letter, level to +-12 degrees
        val seg = Mat.zeros(H, W, CvType.CV_8U)
        run {
            val o = Mat(); var a = -12.0
            while (a <= 12.0) {
                val k = lineKernel(L + 2, L, a, (L + 1) / 2.0, (L + 1) / 2.0)
                Imgproc.morphologyEx(inkM, o, Imgproc.MORPH_OPEN, k); Core.bitwise_or(seg, o, seg); k.release(); a += 2.0
            }
            o.release()
        }
        val segD = Mat(); Imgproc.dilate(seg, segD, Mat.ones(3, 3, CvType.CV_8U))
        val sdB = ByteArray(N); segD.get(0, 0, sdB); segD.release()
        val chroma = FloatArray(N)
        run {
            val lb = Mat(); Imgproc.cvtColor(img, lb, Imgproc.COLOR_BGR2Lab)
            val px = ByteArray(N * 3); lb.get(0, 0, px); lb.release()
            val c = Mat(H, W, CvType.CV_32F)
            c.put(0, 0, FloatArray(N) {
                val a = (px[it * 3 + 1].toInt() and 0xff) - 128.0; val b = (px[it * 3 + 2].toInt() and 0xff) - 128.0
                sqrt(a * a + b * b).toFloat()
            })
            Imgproc.blur(c, c, Size(3.0, 3.0)); c.get(0, 0, chroma); c.release()
        }
        // printed rules and frame edges: long nearly level ink once small breaks are bridged
        val rules = ByteArray(N)
        run {
            val bridged = Mat(); Imgproc.morphologyEx(inkM, bridged, Imgproc.MORPH_CLOSE, Mat.ones(1, 5, CvType.CV_8U))
            val LR = 14 * th; val rows = LR / 20 * 2 + 3
            val acc = Mat.zeros(H, W, CvType.CV_8U); val o = Mat()
            for (a in -2..2) {
                val k = Mat.zeros(rows, LR, CvType.CV_8U); val t = tan(Math.toRadians(a.toDouble()))
                for (x in 0 until LR) k.put(Math.round(rows / 2 + (x - LR / 2.0) * t).toInt(), x, byteArrayOf(1))
                Imgproc.morphologyEx(bridged, o, Imgproc.MORPH_OPEN, k); Core.bitwise_or(acc, o, acc); k.release()
            }
            Imgproc.dilate(acc, acc, Mat.ones(3, 3, CvType.CV_8U)); Core.bitwise_and(acc, inkM, acc)
            acc.get(0, 0, rules); listOf(bridged, acc, o).forEach { it.release() }
        }
        // the bank: letter-sized print pieces off the lines whose shape the page prints three times or more
        class Cand(val w: Int, val h: Int, val v: FloatArray, val m: Mat)
        val cand = ArrayList<Cand>()
        for (k in 1 until nc) {
            val x = sa[k * 5]; val y = sa[k * 5 + 1]; val bw = sa[k * 5 + 2]; val bh = sa[k * 5 + 3]; val a = sa[k * 5 + 4]
            if (a < 12 || bh < 0.4 * th || bh > 1.7 * th || bw > 2.2 * th) continue
            var touch = false; var pc = 0; var cnt = 0
            for (yy in y until y + bh) for (xx in x until x + bw) {
                val i = yy * W + xx
                if (la[i] != k) continue
                cnt++; if (sdB[i].toInt() != 0) touch = true; if (printMask[i]) pc++
            }
            if (touch || pc * 2 < cnt) continue
            val m = Mat(bh, bw, CvType.CV_8U)
            m.put(0, 0, ByteArray(bw * bh) { if (la[(y + it / bw) * W + x + it % bw] == k) 1 else 0 })
            cand.add(Cand(bw, bh, shape(m), m))
        }
        val bank = ArrayList<Cand>()
        for (i in cand.indices) {
            val c = cand[i]; var tw = 0
            for (j in cand.indices) if (j != i && abs(cand[j].w - c.w) <= 1 && abs(cand[j].h - c.h) <= 1 && dot(cand[j].v, c.v) > 0.93f) tw++
            if (tw >= 2 && bank.none { abs(it.w - c.w) <= 1 && abs(it.h - c.h) <= 1 && dot(it.v, c.v) > 0.97f }) bank.add(c)
        }
        if (bank.isEmpty()) { cand.forEach { it.m.release() }; inkM.release(); lab.release(); seg.release(); return null }
        val wts = bank.map { weights(it.m) }
        val wm = median(wts.map { it.first }.toDoubleArray())
        val kept = bank.indices.filter { abs(wts[it].first - wm) <= 0.25 * wm }
        val wbank = median(kept.map { awidth(bank[it].m) }.toDoubleArray())
        fun glyph(c: Cand): Glyph {
            val t = Mat(); c.m.convertTo(t, CvType.CV_32F)
            val nT = Core.sumElems(t).`val`[0]
            // the letter's hull less the letter: ink there is ink the letter does not explain
            val hull = Mat.zeros(c.h, c.w, CvType.CV_8U)
            val cs = ArrayList<MatOfPoint>(); Imgproc.findContours(c.m.clone(), cs, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            val pts = cs.flatMap { it.toList() }
            val all = MatOfPoint(*pts.toTypedArray()); val hi = MatOfInt(); org.opencv.geometry.Geometry.convexHull(all, hi)
            val hp = MatOfPoint(*hi.toArray().map { pts[it] }.toTypedArray())
            Imgproc.fillPoly(hull, listOf(hp), Scalar(1.0))
            val rr = Mat(); Core.subtract(hull, c.m, rr); Core.max(rr, Scalar(0.0), rr); rr.convertTo(rr, CvType.CV_32F)
            val bits = BooleanArray(c.w * c.h); val mb = ByteArray(c.w * c.h); c.m.get(0, 0, mb)
            var last = 0
            for (i in mb.indices) { bits[i] = mb[i].toInt() != 0; if (bits[i]) last = max(last, i / c.w) }
            hull.release(); hi.release(); all.release(); hp.release()
            return Glyph(c.w, c.h, t, rr, nT, last, bits)
        }
        val glyphs = kept.map { glyph(bank[it]) }
        // tailed letters of every weight the page prints (a bold "g"), for what hangs below a struck line
        val tails = bank.filter { it.h >= 1.2 * th }.map { glyph(it) }
        cand.forEach { it.m.release() }
        val rSum = glyphs.map { max(1.0, Core.sumElems(it.r).`val`[0]) }

        val sl = Mat(); val sst = Mat(); val sce = Mat()
        val ns = Imgproc.connectedComponentsWithStats(seg, sl, sst, sce, 8, CvType.CV_32S)
        val ss = IntArray(ns * 5); sst.get(0, 0, ss); sst.release(); sce.release()
        val ls = IntArray(N); sl.get(0, 0, ls); sl.release()
        val segB = ByteArray(N); seg.get(0, 0, segB)
        val pen = BooleanArray(N); val prt = BooleanArray(N); val lines = BooleanArray(N); val und = BooleanArray(N); val gap = BooleanArray(N)
        val rest = BooleanArray(N); val hang = BooleanArray(N); val paint = BooleanArray(N)
        val todo = ArrayList<IntArray>() // s, ruled
        for (s in 1 until ns) {
            val x = ss[s * 5]; val y = ss[s * 5 + 1]; val w = ss[s * 5 + 2]; val h = ss[s * 5 + 3]
            if (w > 12 * th || max(w, h) < max(L.toDouble(), MIN_LEN * th)) continue // a strike runs past a letter or so
            val px = ArrayList<Int>(); val py = ArrayList<Int>()
            var onRule = 0
            val chs = ArrayList<Double>()
            for (yy in y until y + h) for (xx in x until x + w) {
                val i = yy * W + xx
                if (ls[i] != s) continue
                px.add(xx); py.add(yy); if (rules[i].toInt() != 0) onRule++; chs.add(chroma[i].toDouble())
            }
            if (onRule * 2 > px.size) continue
            // coloured ink is the colour step's; this one is for neutral pens (black, pencil) only
            if (median(chs.toDoubleArray()) >= 8.0) continue
            // ...nor a coloured pen stroke run into a printed line (a red curl under a word joining its underline)
            if (chs.count { it >= 8.0 } >= 0.2 * chs.size) continue
            // a hand strike is straight; a printed arc (a clock face, a bracket) bends
            val m = px.size.toDouble()
            var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
            for (i in px.indices) { sx += px[i]; sy += py[i]; sxx += px[i].toDouble() * px[i]; sxy += px[i].toDouble() * py[i] }
            val den = m * sxx - sx * sx
            if (px.size < 2 || den <= 0.0) continue
            val k = (m * sxy - sx * sy) / den; val c0 = (sy - k * sx) / m
            var mr = 0.0
            if (px.size > 3) {
                for (i in px.indices) mr = max(mr, abs(py[i] - (k * px[i] + c0)))
                if (mr > 0.35 * th) continue
            }
            val ruled = mr <= 1.0 // ruler-straight: a printed line (a hand line wavers by a pixel or two)
            // a piece of a long printed rule (an answer line the writing breaks up): the ink runs on
            // past its ends, thin like a rule; a pen stroke stops
            run {
                val ptp = px.max() - px.min()
                val thick = if (h < 0.5 * th) h else max(2, Math.round(px.size.toDouble() / max(1, ptp + 1)).toInt())
                var run = 0; var tot = 0; var one = false
                for ((xe, dx) in listOf(x to -1, x + w - 1 to 1)) {
                    var cy = Math.round(k * xe + c0).toInt(); var r = 0; var nn = 0
                    for (i in 1..10 * th) {
                        val cx = xe + dx * i
                        if (cx < 0 || cx >= W) break
                        nn++
                        var hit = -1
                        for (o in intArrayOf(0, -1, 1)) { val yy = cy + o; if (yy in 0 until H && inkAt(yy * W + cx)) { hit = yy; break } }
                        if (hit >= 0) {
                            cy = hit; var a0 = cy; var b0 = cy
                            while (a0 > 0 && inkAt((a0 - 1) * W + cx)) a0--
                            while (b0 < H - 1 && inkAt((b0 + 1) * W + cx)) b0++
                            if (b0 - a0 + 1 <= max(thick + 2.0, 0.4 * th)) r++ // thin like a rule, not a letter's stem
                        }
                    }
                    run += r; tot += nn
                    one = one || (nn >= 3 * th && r >= 0.9 * nn) // a frame's edge runs on to one side only
                }
                if ((tot > 0 && run >= 0.7 * tot) || one) return@run
                todo.add(intArrayOf(s, if (ruled) 1 else 0))
            }
        }
        // the lines are judged apart and their results only OR-ed in: run them across the cores
        val accepted = java.util.concurrent.atomic.AtomicInteger()
        // accepted strikes (height, baseline at the page's rows) and the lines that failed only for showing
        // too little beside the letters: judged again beside the accepted ones on their printed line
        val peers = java.util.Collections.synchronizedList(ArrayList<DoubleArray>())
        val soft = java.util.Collections.synchronizedList(ArrayList<IntArray>())
        // lines that passed all but showing in open paper (a faint scan shows a strike little beside its
        // letters): three or more of them at one height over one printed line vouch for each other
        val shy = java.util.Collections.synchronizedList(ArrayList<DoubleArray>())
        // a strike on a line of printed text (words written along a baseline), not on a lone word in a box,
        // a table or a picture: print letters standing on its baseline either side of it
        val tolB = max(2.0, 0.12 * th)
        fun textLine(pr: DoubleArray): Boolean {
            var wide = 0.0
            for (k in 1 until nc) {
                val x = sa[k * 5]; val y = sa[k * 5 + 1]; val bw = sa[k * 5 + 2]; val bh = sa[k * 5 + 3]
                if (bh < 0.5 * th || bh > 2.0 * th || abs(y + bh - 1 - pr[1]) > tolB) continue
                if (x + bw < pr[2] - ROW * th || x > pr[3] + ROW * th) continue
                var n = 0; var pc = 0
                for (yy in y until y + bh) for (xx in x until x + bw) { val i = yy * W + xx
                    if (la[i] == k) { n++; if (printMask[i]) pc++ } }
                if (pc < 0.3 * n) continue
                wide += bw
                if (wide >= ROW_WIDTH * th) return true
            }
            return false
        }
        // a line of bold print (a heading, a word list): the bank holds the body font only, so its tailed letters
        // cannot be told from a flick; the ink below such a line is left alone
        fun bold(base: Double): Boolean {
            val ws = ArrayList<Double>()
            for (k in 1 until nc) {
                val x = sa[k * 5]; val y = sa[k * 5 + 1]; val bw = sa[k * 5 + 2]; val bh = sa[k * 5 + 3]
                if (bh < 0.6 * th || bh > 1.15 * th || bw > 1.5 * th || abs(y + bh - 1 - base) > tolB) continue
                if (!printMask[(y + bh - 1) * W + x + bw / 2] && !printMask[y * W + x + bw / 2]) continue
                val m = Mat(bh, bw, CvType.CV_8U); m.put(0, 0, ByteArray(bw * bh) { if (la[(y + it / bw) * W + x + it % bw] == k) 1 else 0 })
                ws.add(awidth(m)); m.release()
            }
            return ws.isNotEmpty() && median(ws.toDoubleArray()) > 1.3 * wbank
        }
        // the line rules hold on a line of body text: not on bold print, whose crossbars and joins run level too
        fun bodyLine(pr: DoubleArray) = textLine(pr) && !bold(pr[1])
        val pool = java.util.concurrent.Executors.newFixedThreadPool(max(1, Runtime.getRuntime().availableProcessors() - 1))
        try {
            for (pass in 0..1) {
                if (pass == 1) {
                    val sh = shy.sortedWith(compareBy({ it[1] }, { it[0] }, { it[2] }))
                    for (a in sh) {
                        val group = sh.filter { abs(it[1] - a[1]) <= tolB && abs(it[0] - a[0]) <= PEER * th }
                        if (parts and 1 != 0 && group.size >= 3 && bodyLine(a) && peers.none { abs(it[1] - a[1]) <= tolB && abs(it[0] - a[0]) <= PEER * th && it[2] == a[2] }) peers.add(a)
                    }
                }
                val near = if (pass == 0) null else peers.filter { bodyLine(it) }
                // ...those near an accepted strike's height only
                val batch = if (pass == 0) todo else soft.filter { t ->
                    val cy = ss[t[0] * 5 + 1] + ss[t[0] * 5 + 3] / 2.0
                    near!!.any { abs(cy - it[0]) <= th }
                }
                pool.invokeAll(batch.map { t ->
                    java.util.concurrent.Callable {
                        val s = t[0]; val x = ss[s * 5]; val y = ss[s * 5 + 1]; val w = ss[s * 5 + 2]; val h = ss[s * 5 + 3]
                        when (judge(s, x, y, w, h, th, t[1] == 1, W, H, ink, segB, ls, printMask, glyphs, rSum, wbank, pen, prt, lines, und, gap, rest, paint, near, peers, shy)) {
                            1 -> accepted.incrementAndGet()
                            2 -> soft.add(t)
                        }
                    }
                })
            }
            // short straight runs at an accepted strike's height on its printed line (a faint scan breaks a strike
            // over "a" or "/-music" below the first pass's length; a wavy one bends past the arc test), judged
            // beside those strikes
            // (on a line struck through word after word: three strikes or more on its baseline, between the first
            // and the last of them)
            val near2 = peers.filter { a -> bodyLine(a) && peers.count { abs(it[1] - a[1]) <= tolB && abs(it[0] - a[0]) <= PEER * th } >= 3 }
            if (parts and 2 != 0 && near2.isNotEmpty()) {
                val L2 = max(5, Math.round(1.0 * th).toInt())
                val seg2 = Mat.zeros(H, W, CvType.CV_8U)
                run {
                    val o = Mat(); var a = -12.0
                    while (a <= 12.0) {
                        val k = lineKernel(L2 + 2, L2, a, (L2 + 1) / 2.0, (L2 + 1) / 2.0)
                        Imgproc.morphologyEx(inkM, o, Imgproc.MORPH_OPEN, k); Core.bitwise_or(seg2, o, seg2); k.release(); a += 2.0
                    }
                    o.release()
                }
                val band = ByteArray(N)
                for (pr in near2) {
                    val same = near2.filter { abs(it[1] - pr[1]) <= tolB && abs(it[0] - pr[0]) <= PEER * th }
                    val r0 = max(0, (pr[0] - 0.5 * th).toInt()); val r1 = min(H, (pr[0] + 0.5 * th).toInt() + 1)
                    val c0 = max(0, (same.minOf { it[2] } - 4.0 * th).toInt()); val c1 = min(W, (same.maxOf { it[3] } + 8.0 * th).toInt())
                    for (r in r0 until r1) for (c in c0 until c1) band[r * W + c] = 1
                }
                // (not the lines judged already; those the first look set aside, a wavy strike taken for a
                // printed arc among them, are cut up here at the strikes' height)
                val judged = BooleanArray(ns); for (t in todo) judged[t[0]] = true
                val s2b = ByteArray(N); seg2.get(0, 0, s2b)
                for (i in 0 until N) if (band[i].toInt() == 0 || judged[ls[i]]) s2b[i] = 0
                seg2.put(0, 0, s2b)
                val l2 = Mat(); val st2 = Mat(); val ce2 = Mat()
                val n2 = Imgproc.connectedComponentsWithStats(seg2, l2, st2, ce2, 8, CvType.CV_32S)
                val ss2 = IntArray(n2 * 5); st2.get(0, 0, ss2); val ls2 = IntArray(N); l2.get(0, 0, ls2)
                listOf(seg2, l2, st2, ce2).forEach { it.release() }
                val segB2 = ByteArray(N) { if (judged[ls[it]] || s2b[it].toInt() != 0) 1 else 0 }
                val short = (1 until n2).filter { s2 ->
                    val x = ss2[s2 * 5]; val y = ss2[s2 * 5 + 1]; val w = ss2[s2 * 5 + 2]; val h = ss2[s2 * 5 + 3]
                    if (w > 12 * th || max(w, h) < L2) return@filter false
                    var n = 0; var taken = 0; var onRule = 0
                    for (yy in y until y + h) for (xx in x until x + w) { val i = yy * W + xx
                        if (ls2[i] != s2) continue
                        n++; if (pen[i] || lines[i]) taken++; if (rules[i].toInt() != 0) onRule++ }
                    taken * 2 < n && onRule * 2 < n
                }
                pool.invokeAll(short.map { s2 ->
                    java.util.concurrent.Callable {
                        val x = ss2[s2 * 5]; val y = ss2[s2 * 5 + 1]; val w = ss2[s2 * 5 + 2]; val h = ss2[s2 * 5 + 3]
                        if (judge(s2, x, y, w, h, th, false, W, H, ink, segB2, ls2, printMask, glyphs, rSum, wbank, pen, prt, lines, und, gap, rest, paint, near2, peers, shy, true) == 1) accepted.incrementAndGet()
                    }
                })
            }
        } finally { pool.shutdown() }
        // the small letters' top on a baseline: the median top of the print pieces as tall as an "o" standing on it
        fun xTop(base: Double): Double? {
            val tops = ArrayList<Double>()
            for (k in 1 until nc) {
                val x = sa[k * 5]; val y = sa[k * 5 + 1]; val bw = sa[k * 5 + 2]; val bh = sa[k * 5 + 3]
                if (bh < 0.6 * th || bh > 1.15 * th || bw > 1.5 * th || abs(y + bh - 1 - base) > tolB) continue
                if (!printMask[(y + bh - 1) * W + x + bw / 2] && !printMask[y * W + x + bw / 2]) continue
                tops.add(y.toDouble())
            }
            return if (tops.size < 3) null else median(tops.toDoubleArray())
        }
        if (parts and 4 != 0) hanging(peers.filter { bodyLine(it) }, th, W, H, ink, rules, printMask, tails, wbank, ::xTop, pen, hang)
        (glyphs + tails).forEach { it.t.release(); it.r.release() }
        inkM.release(); lab.release(); seg.release()
        info = "text %d px, bank %d letters, lines %d, strikes %d".format(th, glyphs.size, todo.size, accepted.get())
        return arrayOf(pen, prt, lines, und, gap, rest, hang, paint)
    }

    /**
     * A line's ink followed out from its straight run: up to [EXT] text heights past each end while it runs
     * on unbroken, and through the gaps inside it, a column at a time along the fitted line (1 px of drift a
     * step, no further than a quarter text height off it), while the ink stays as thin as the run (a
     * letter's stem stops it).
     * Ink a letter explains is left out.
     */
    private fun trace(I: FloatArray, own: BooleanArray, cover: BooleanArray, ww: Int, wh: Int, th: Int, stemMax: Double): BooleanArray {
        val out = BooleanArray(ww * wh)
        var n = 0.0; var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
        val has = BooleanArray(ww)
        for (r in 0 until wh) for (c in 0 until ww) if (own[r * ww + c]) {
            n++; sx += c; sy += r; sxx += c.toDouble() * c; sxy += c.toDouble() * r; has[c] = true
        }
        val den = n * sxx - sx * sx
        if (n < 2 || den <= 0.0) return out
        val k = (n * sxy - sx * sy) / den; val c0 = (sy - k * sx) / n
        val thick = max(1, Math.rint(n / has.count { it }).toInt())
        val drift = max(2.0, 0.25 * th)
        fun ink(r: Int, c: Int) = I[r * ww + c] > 0
        fun walk(cols: IntProgression, gaps: Int) {
            var cy = -1; var gap = 0; var stem = 0
            for (cx in cols) {
                if (cx < 0 || cx >= ww) return
                if (has[cx]) { cy = -1; gap = 0; continue }
                val py = k * cx + c0; val y0 = if (cy < 0) Math.rint(py).toInt() else cy
                var yy = -1
                for (o in intArrayOf(0, -1, 1)) { val r = y0 + o; if (r in 0 until wh && ink(r, cx)) { yy = r; break } }
                if (yy < 0) { if (++gap > gaps) return; continue }
                var a = yy; var b = yy
                while (a > 0 && ink(a - 1, cx)) a--
                while (b < wh - 1 && ink(b + 1, cx)) b++
                if (abs(yy - py) > drift) return // off the line
                if (b - a + 1 > thick + (if (gaps > 0) 2 else 0)) {
                    // a letter's stem: past the ends, the pen may cross a letter the font explains to go on
                    stem++
                    if (gaps > 0 || !cover[yy * ww + cx] || stem > stemMax * th) return
                    continue
                }
                gap = 0; cy = yy; stem = 0
                for (r in a..b) if (!cover[r * ww + cx]) out[r * ww + cx] = true
            }
        }
        val xa = has.indexOfFirst { it }; val xb = has.indexOfLast { it }; val reach = (EXT * th).toInt()
        // past the ends the ink runs on unbroken and no thicker than the run (a gap or a thicker mark there
        // is the next mark: a printed dash)
        walk(xa - 1 downTo xa - reach, 0); walk(xb + 1 until xb + 1 + reach, 0)
        // gaps inside the run
        var xi = xa
        while (xi <= xb) {
            if (has[xi]) { xi++; continue }
            var xj = xi
            while (xj <= xb && !has[xj]) xj++
            walk(xi until xj, 2); xi = xj
        }
        return out
    }

    /**
     * The flick a pen makes where it lands or lifts, at either end of a strike ("\\health"): ink joined to the
     * pen's last columns that no letter explains, within [HOOK] text heights of that end, and small — no
     * taller than [HOOK_H] text heights (a slash or a letter the bank lacks runs on: then none is taken).
     */
    private fun hooks(p: BooleanArray, lb: ByteArray, I: FloatArray, cover: BooleanArray, ww: Int, wh: Int, th: Int) {
        var xa = ww; var xb = -1
        for (j in p.indices) if (p[j]) { val c = j % ww; if (c < xa) xa = c; if (c > xb) xb = c }
        if (xb < 0) return
        val reach = HOOK * th
        for (xe in intArrayOf(xa, xb)) {
            val seen = BooleanArray(p.size); val q = ArrayDeque<Int>(); val got = ArrayList<Int>()
            var ra = wh; var rb = -1
            for (j in p.indices) if (p[j] && abs(j % ww - xe) <= 1) { seen[j] = true; q.add(j); ra = min(ra, j / ww); rb = max(rb, j / ww) }
            val r0 = (ra + rb) / 2
            var bad = false
            while (q.isNotEmpty() && !bad) {
                val j = q.removeFirst(); val r = j / ww; val c = j % ww
                for (dr in -1..1) for (dc in -1..1) {
                    val rr = r + dr; val cc = c + dc
                    if (rr !in 0 until wh || cc !in 0 until ww) continue
                    val k = rr * ww + cc
                    if (cover[k] && !p[j]) { bad = true; break }   // part of a letter the font explains
                    if (seen[k] || I[k] <= 0f || p[k] || cover[k]) continue
                    seen[k] = true
                    if (abs(cc - xe) > reach || abs(rr - r0) > reach) { bad = true; break }
                    got.add(k); q.add(k)
                }
            }
            // (a pixel or two where the pen meets a slash or a letter is no flick)
            if (bad || got.size < 3) continue
            val rows = got.map { it / ww }
            if (rows.max() - rows.min() + 1 > HOOK_H * th) continue
            for (k in got) { p[k] = true; lb[k] = 1 }
        }
    }

    /** One candidate line in its window: the letters it crosses, and the pen they leave unexplained. */
    private fun judge(s: Int, x: Int, y: Int, w: Int, h: Int, th: Int, ruled: Boolean, W: Int, H: Int, ink: ByteArray, segB: ByteArray, ls: IntArray,
                      printMask: BooleanArray, glyphs: List<Glyph>, rSum: List<Double>, wbank: Double,
                      pen: BooleanArray, prt: BooleanArray, lines: BooleanArray, und: BooleanArray, gap: BooleanArray, rest: BooleanArray, paint: BooleanArray,
                      near: List<DoubleArray>?, peers: MutableList<DoubleArray>, shy: MutableList<DoubleArray>, short: Boolean = false): Int {
        val x0 = max(0, x - th); val x1 = min(W, x + w + th); val y0 = max(0, y - (1.2 * th).toInt()); val y1 = min(H, y + h + (1.2 * th).toInt())
        val ww = x1 - x0; val wh = y1 - y0; val wn = ww * wh
        val I = FloatArray(wn); val sg = ByteArray(wn); val own = BooleanArray(wn)
        var inkSum = 0.0
        for (r in 0 until wh) for (c in 0 until ww) {
            val i = (y0 + r) * W + x0 + c; val j = r * ww + c
            if (ink[i].toInt() != 0) { I[j] = 1f; inkSum++ }
            sg[j] = if (segB[i].toInt() != 0) 1 else 0
            own[j] = ls[i] == s
        }
        // pictures and filled boxes are dense with ink; a line of text is mostly paper
        if (inkSum / wn > 0.3) return 0
        val sgM = Mat(wh, ww, CvType.CV_8U); sgM.put(0, 0, sg)
        val d5 = Mat(); Imgproc.dilate(sgM, d5, Mat.ones(5, 5, CvType.CV_8U))
        val d5b = ByteArray(wn); d5.get(0, 0, d5b); d5.release(); sgM.release()
        // bold print: its strokes are thicker than the body font's, and the bank holds no bold letter
        run {
            val rest = Mat(wh, ww, CvType.CV_8U); var cnt = 0
            rest.put(0, 0, ByteArray(wn) {
                val r = it / ww; val c = it % ww
                if (I[it] > 0 && d5b[it].toInt() == 0 && printMask[(y0 + r) * W + x0 + c]) { cnt++; 1 } else 0
            })
            val bold = cnt > 20 && awidth(rest) > 1.2 * wbank
            rest.release()
            if (bold) return 0
        }
        // the window seen off the pen: Ie the ink, Id with 1 px of slack, clean5 away from any line
        fun mat(f: (Int) -> Float): Mat { val m = Mat(wh, ww, CvType.CV_32F); m.put(0, 0, FloatArray(wn) { f(it) }); return m }
        val cleanH = mat { if (sg[it].toInt() == 0) 1f else 0f }
        val ie = mat { if (sg[it].toInt() == 0) I[it] else 0f }
        val iM = mat { I[it] }; val idM = Mat(); Imgproc.dilate(iM, idM, Mat.ones(3, 3, CvType.CV_8U))
        Core.multiply(idM, cleanH, idM)
        val iClean = mat { if (d5b[it].toInt() == 0) I[it] else 0f }
        val onl = mat { sg[it].toFloat() }
        val hits = ArrayList<Hit>()
        for ((gi, g) in glyphs.withIndex()) {
            if (g.h > wh || g.w > ww) continue
            // staged: each later match only when some place still passes (same result, far fewer matches)
            val (den, rc) = match(cleanH, g.t)
            val (ex, _) = match(ie, g.t)
            if (den.indices.none { den[it] >= 0.5 * g.n && ex[it] / max(den[it].toDouble(), 1.0) >= 0.8 }) continue
            val (hd, _) = match(idM, g.t)
            val pass = BooleanArray(den.size)
            for (i in den.indices) {
                val d = max(den[i].toDouble(), 1.0)
                pass[i] = den[i] >= 0.5 * g.n && ex[i] / d >= 0.8 && hd[i] / d >= 0.97
            }
            if (pass.none { it }) continue
            val (xt, _) = match(iClean, g.r)
            val ok = BooleanArray(den.size) { pass[it] && xt[it] / rSum[gi] <= 0.1 }
            if (ok.none { it }) continue
            val offn = ex; val (op, _) = match(onl, g.t)
            for (i in den.indices) if (ok[i]) {
                val d = max(den[i].toDouble(), 1.0)
                hits.add(Hit(hd[i] / d - 3 * xt[i] / rSum[gi], g.n, i % rc, i / rc, gi, op[i].toDouble(), ex[i] / d, offn[i].toDouble()))
            }
        }
        listOf(cleanH, ie, iM, idM, iClean, onl).forEach { it.release() }
        val found = hits.sortedWith(compareBy<Hit>({ -Math.round(it.sc * 100) / 100.0 }, { -it.n }))
        // a letter the pen crosses ("o") is no other letter that claims the pen's pixels ("e"): of two
        // letters in one place that fit the clean ink as exactly, the one that explains more of it
        val cell = HashMap<Long, MutableList<Int>>()
        for ((i, f) in found.withIndex()) cell.getOrPut(f.x.toLong() shl 32 or f.y.toLong()) { ArrayList() }.add(i)
        // the line runs on out of the letter on both sides at its height: what it draws inside may be the
        // line's, not a crossbar ("o" struck through, not "e")
        fun through(f: Hit): Boolean {
            val g = glyphs[f.g]; var l = false; var r = false
            for (rr in f.y until min(wh, f.y + g.h)) {
                for (c in max(0, f.x - 2) until f.x) if (own[rr * ww + c]) l = true
                for (c in f.x + g.w until min(ww, f.x + g.w + 2)) if (own[rr * ww + c]) r = true
            }
            return l && r
        }
        // the line's rise across the letter's middle: 2 px or more is no level crossbar
        fun slant(f: Hit): Boolean {
            val g = glyphs[f.g]; val third = max(1, g.w / 3)
            fun mid(c0: Int, c1: Int): Double? {
                val rs = ArrayList<Double>()
                for (c in max(0, c0) until min(ww, c1)) for (r in f.y until min(wh, f.y + g.h)) if (own[r * ww + c]) rs.add(r.toDouble())
                return if (rs.isEmpty()) null else median(rs.toDoubleArray())
            }
            val l = mid(f.x, f.x + third) ?: return false; val r = mid(f.x + g.w - third, f.x + g.w) ?: return false
            // ...through the letter's middle, not along its foot (an underline run into the letters)
            val c = mid(f.x, f.x + g.w) ?: return false
            return abs(r - l) >= 2.0 && c >= f.y + 0.25 * g.h && c <= f.y + 0.75 * g.h
        }
        // what the line draws inside the letter runs on in the line's own direction, fitted on its run either
        // side (a crossbar is level: a line not level by 1 px across the letter that the inside follows is the
        // line's, not the letter's)
        fun inLine(f: Hit): Boolean {
            val g = glyphs[f.g]
            var n = 0.0; var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0
            for (r in 0 until wh) for (c in max(0, f.x - 2 * g.w) until min(ww, f.x + 3 * g.w)) {
                if (c in f.x until f.x + g.w || !own[r * ww + c]) continue
                n++; sx += c; sy += r; sxx += c.toDouble() * c; sxy += c.toDouble() * r
            }
            val den = n * sxx - sx * sx
            if (n < 6 || den <= 0.0) return false
            val k = (n * sxy - sx * sy) / den; val c0 = (sy - k * sx) / n
            if (abs(k) * g.w < 1.0) return false
            val res = ArrayList<Double>()
            for (c in f.x + 1 until min(ww, f.x + g.w - 1)) for (r in f.y until min(wh, f.y + g.h)) if (own[r * ww + c]) res.add(abs(r - (k * c + c0)))
            return res.size >= 3 && median(res.toDoubleArray()) <= 1.0
        }
        // ink beside the line that letter b holds and letter a does not (within 1 px)
        fun more(b: Hit, a: Hit): Int {
            val gb = glyphs[b.g]; val ga = glyphs[a.g]; var n = 0
            for (r in 0 until gb.h) for (c in 0 until gb.w) {
                if (!gb.bits[r * gb.w + c]) continue
                val yy = b.y + r; val xx = b.x + c; val j = yy * ww + xx
                if (I[j] <= 0f || sg[j].toInt() != 0) continue
                var inA = false
                for (dr in -1..1) for (dc in -1..1) { val ar = yy + dr - a.y; val ac = xx + dc - a.x
                    if (ar in 0 until ga.h && ac in 0 until ga.w && ga.bits[ar * ga.w + ac]) inA = true }
                if (!inA) n++
            }
            return n
        }
        val sw = found.map { f ->
            var best = f
            val thr = through(f)
            val near = ArrayList<Int>()
            for (dy in -1..1) for (dx in -1..1) cell[(f.x + dx).toLong() shl 32 or (f.y + dy).toLong()]?.let { near.addAll(it) }
            near.sort()
            for (j in near) {
                val g2 = found[j]; val a = glyphs[g2.g]; val b = glyphs[f.g]
                if (g2.onpen >= best.onpen - 2) continue
                if (abs(a.h - b.h) > 1 || abs(a.w - b.w) > 1) continue
                if (g2.exact >= f.exact - 0.02 && g2.offn >= best.offn + 2) best = g2
            }
            // a closed letter the line runs through in its own direction (slanting, or on the line fitted either side):
            // of the letters here, the one with least of it on the line, half as much or less, that leaves none of
            // the ink beside the line this one holds unexplained (an "o" struck through, where the pixels cannot
            // tell it from an "e"; a "c" leaves the "e"'s closed side) — whatever the order the hits came in
            // (judged against this hit and the one it gave way to above, whichever finds such a letter)
            if (thr && glyphs[f.g].closed && (slant(f) || inLine(f))) {
                val o = listOf(f, best).mapNotNull { ref -> val gf = glyphs[ref.g]
                    near.map { found[it] }.filter { g2 -> val a = glyphs[g2.g]
                        abs(a.h - gf.h) <= 1 && abs(a.w - gf.w) <= 1 && g2.exact >= ref.exact - 0.05 && g2.onpen <= 0.5 * ref.onpen && more(ref, g2) <= 4 }
                        .minWithOrNull(compareBy({ it.onpen }, { -it.exact })) }
                    .minWithOrNull(compareBy({ it.onpen }, { -it.exact }))
                if (o != null) best = o
            }
            Hit(f.sc, best.n, best.x, best.y, best.g, best.onpen, best.exact, best.offn)
        }
        val cover = BooleanArray(wn); val thru = BooleanArray(ww); val boxed = BooleanArray(ww)
        // on a line a strike was accepted on, a letter of the font standing on that line's baseline is print
        // though the steps before took the whole word for pen ("and /" struck through)
        val tol = max(2.0, 0.12 * th)
        val lineAt = near?.let { nr ->
            val rows = ArrayList<Double>()
            for (r in 0 until wh) for (c in 0 until ww) if (own[r * ww + c]) rows.add(r.toDouble())
            val l0 = y0 + median(rows.toDoubleArray())
            // the baseline the accepted strikes at this height agree on (their order is the threads')
            val bs = nr.filter { abs(l0 - it[0]) <= PEER * th }.map { it[1] }
            if (bs.isEmpty()) null else doubleArrayOf(l0, median(bs.toDoubleArray()))
        }
        val feet = ArrayList<Double>(); val allFeet = ArrayList<Double>(); val placed = ArrayList<IntArray>()
        // a letter fitted inside a bigger one ("o" in a "d"'s bowl) gives way to the bigger one fitting as well
        val pick = ArrayList<Hit>(); val whole = ArrayList<IntArray>()
        for (f in sw) {
            val g = glyphs[f.g]
            fun bit(h: Hit, r: Int, c: Int): Boolean { val q = glyphs[h.g]; val rr = r - h.y; val cc = c - h.x
                return rr in 0 until q.h && cc in 0 until q.w && q.bits[rr * q.w + cc] }
            val over = pick.filter { h ->
                val q = glyphs[h.g]; var n = 0
                for (r in 0 until q.h) for (c in 0 until q.w) if (q.bits[r * q.w + c] && bit(f, h.y + r, h.x + c)) n++
                n > 0.25 * min(q.n, g.n)
            }
            if (over.isNotEmpty()) {
                // (a sure fit on the first pass; beside the strikes on a line, a looser one: the letters the steps
                // before took for pen, "and")
                val inside = over.all { h ->
                    val q = glyphs[h.g]; var n = 0
                    for (r in 0 until q.h) for (c in 0 until q.w) if (q.bits[r * q.w + c]) {
                        var near = false
                        for (dr in -1..1) for (dc in -1..1) if (bit(f, h.y + r + dr, h.x + c + dc)) near = true
                        if (near) n++
                    }
                    n >= 0.9 * q.n && g.n >= 1.15 * q.n && f.sc >= (if (near != null) 0.8 else 0.95)
                }
                if (!inside) continue
                pick.removeAll(over.toSet())
            }
            pick.add(f)
        }
        for (f in pick) {
            val g = glyphs[f.g]
            var clash = 0
            for (r in 0 until g.h) for (c in 0 until g.w) if (g.bits[r * g.w + c] && cover[(f.y + r) * ww + f.x + c]) clash++
            if (clash > 0.25 * g.n) continue
            placed.add(intArrayOf(f.x, f.y, f.g))
            var onPrint = 0
            for (r in 0 until g.h) for (c in 0 until g.w) if (g.bits[r * g.w + c]) {
                cover[(f.y + r) * ww + f.x + c] = true
                if (printMask[(y0 + f.y + r) * W + x0 + f.x + c]) onPrint++
            }
            for (c in f.x + 1 until f.x + g.w - 1) boxed[c] = true
            // only letters the mask holds as print bear witness (written letters match the font too)
            val byLine = onPrint * 2 < g.n && lineAt != null && abs(y0 + f.y + g.last - lineAt[1]) <= tol
            if (byLine && parts and 8 != 0) whole.add(intArrayOf(f.x, f.y, f.g))
            val isPrint = onPrint * 2 >= g.n || byLine
            if (isPrint) allFeet.add((f.y + g.last).toDouble()) else continue
            // columns where the line runs through the middle of this letter's body
            val b0 = f.y + (0.2 * g.h).toInt(); val b1 = f.y + ceil(0.85 * g.h).toInt()
            var crossed = false
            for (c in f.x until f.x + g.w) for (r in b0 until min(b1, wh)) if (own[r * ww + c]) { thru[c] = true; crossed = true }
            if (crossed) feet.add((f.y + g.last).toDouble())
        }
        for (i in 0 until wn) if (I[i] == 0f) cover[i] = false
        // a strike-through crosses print: much of its length lies inside letters' bodies
        // (pictures, frames and rules match no letter; an underline runs below them)
        val cols = BooleanArray(ww); val ownRows = ArrayList<Double>()
        for (r in 0 until wh) for (c in 0 until ww) if (own[r * ww + c]) { cols[c] = true; ownRows.add(r.toDouble()) }
        val nCols = cols.count { it }
        if ((0 until ww).count { thru[it] && cols[it] } < 0.3 * nCols) return if (near == null) 2 else 0
        // ...letters of one printed line, standing on one baseline: their own (three or more), or that of
        // the print letters around them (a short strike crosses one or two)
        if (feet.isEmpty()) return if (near == null) 2 else 0
        val ly = median(ownRows.toDoubleArray())
        // an accepted strike at this one's height over letters on its baseline: the writer's same line
        val peer = near?.filter { pr -> abs(y0 + ly - pr[0]) <= PEER * th && pr[1] - (y0 + ly) <= BODY * th && feet.any { abs(y0 + it - pr[1]) <= tol } }
            ?.minWithOrNull(compareBy({ abs(y0 + ly - it[0]) }, { it[1] }))
        val fm = median(feet.toDoubleArray())
        val ownOk = feet.size >= 3 && feet.count { abs(it - fm) <= tol } >= max(3.0, 0.6 * feet.size)
        val fa = median(allFeet.toDoubleArray())
        val allOk = allFeet.size >= 3 && feet.count { abs(it - fa) <= tol } >= max(1.0, 0.6 * feet.size) &&
            allFeet.count { abs(it - fa) <= tol } >= 3
        if (!ownOk && !allOk && peer == null) return if (near == null) 2 else 0
        val aligned = if (ownOk || allOk) feet.filter { abs(it - (if (ownOk) fm else fa)) <= tol }
            else feet.filter { abs(y0 + it - peer!![1]) <= tol }
        // ...and above it: an underline or a printed rule runs at the letters' feet
        if (ly > median(aligned.toDoubleArray()) + 0.05 * th) return 0
        // the baseline from every print letter around (a crossed "y" or "g" hangs below it)
        val base = if (!ownOk && !allOk) peer!![1] - y0
            else if (allFeet.size >= 3) median(allFeet.toDoubleArray()) else median(aligned.toDoubleArray())
        if (ly > base) return 0
        // at the baseline itself: a low hand strike, or a printed underline the letters stand on
        if (ruled && ly > base - 0.15 * th) return 0
        var ownN = 0; var ownOpen = 0
        for (i in 0 until wn) if (own[i]) { ownN++; if (!cover[i]) ownOpen++ }
        if (ownOpen < 0.3 * ownN) return 0
        // this line only: its window may hold other lines (a frame's edge) that were not judged here
        val lineM = Mat(wh, ww, CvType.CV_8U); lineM.put(0, 0, ByteArray(wn) { if (own[it]) 1 else 0 })
        Imgproc.dilate(lineM, lineM, Mat.ones(3, 3, CvType.CV_8U))
        val lb = ByteArray(wn); lineM.get(0, 0, lb); lineM.release()
        val p = BooleanArray(wn) { I[it] > 0 && lb[it].toInt() != 0 && !cover[it] }
        // the strike's own ink past the straight run the opening found: its ends and the bends between,
        // followed along the line while it stays thin (a letter's stem stops it) and no letter explains it
        // (through the letters' bodies, well clear of their feet: a low line would cross into tails)
        val ext = trace(I, own, cover, ww, wh, th, if (ly <= base - 0.3 * th) STEM else 0.0)
        // a strike the steps before already took for pen, failed below only because it shows little beside
        // them: its ends and bends, which they left as print
        var ownPen = 0
        for (r in 0 until wh) for (c in 0 until ww) if (own[r * ww + c] && !printMask[(y0 + r) * W + x0 + c]) ownPen++
        val hwLine = ownPen >= HWX * ownN
        val p0 = p.copyOf()
        fun hwx(): Int {
            if (hwLine) for (r in 0 until wh) for (c in 0 until ww) {
                val i = (y0 + r) * W + x0 + c; val j = r * ww + c
                if ((p0[j] || ext[j]) && printMask[i]) pen[i] = true
            }
            return 0
        }
        // the pen shows along its length (between letters, past their strokes); crumbs left inside
        // bold print do not
        val show = BooleanArray(ww)
        for (r in 0 until wh) for (c in 0 until ww) if (p[r * ww + c] && own[r * ww + c]) show[c] = true
        // a short strike shows little beside its letters: one on a line a strike was accepted on, at its height
        val lone = peer ?: near?.filter { abs(y0 + ly - it[0]) <= PEER * th && abs(y0 + base - it[1]) <= tol && base - ly <= BODY * th }
            ?.minWithOrNull(compareBy({ abs(y0 + ly - it[0]) }, { it[1] }))
        if (show.count { it } < 0.4 * nCols && lone == null) {
            if (near == null) { shy.add(doubleArrayOf(y0 + ly, y0 + base, x0.toDouble(), x1.toDouble())); hwx(); return 2 }
            return hwx()
        }
        for (j in 0 until wn) if (ext[j]) { p[j] = true; lb[j] = 1; show[j % ww] = true }
        // ...and in open paper between or beyond the letters: no print stroke stands in that column
        // (two "e"s side by side make a level run of crossbars; a capital the bank lacks, "B", is not
        // boxed but its stems still stand there)
        val free = BooleanArray(ww) { !boxed[it] }
        for (r in 0 until wh) {
            if (abs(r - ly) > GB * th) continue
            for (c in 0 until ww) if (printMask[(y0 + r) * W + x0 + c] && lb[r * ww + c].toInt() == 0) free[c] = false
        }
        // (a short run must still show in open paper, if less: a crossbar at the strike's height shows none)
        val nFree = (0 until ww).count { show[it] && free[it] }
        if (short && nFree < 0.25 * th) {
            // ...or between two letters, where the only ink from the line's feet up to its small letters' top is
            // the run itself, thin (a strike from a slash into its word: print joins no letters there)
            val thickR = max(1, Math.rint(ownN.toDouble() / max(1, nCols)).toInt())
            val top = max(0, Math.round(base - 0.8 * th).toInt()); val bot = min(wh - 1, Math.round(base).toInt())
            var thin = 0
            for (c in 0 until ww) {
                if (!cols[c] || boxed[c]) continue
                var n = 0; var ownHere = 0
                for (r in top..bot) if (I[r * ww + c] > 0) { n++; if (lb[r * ww + c].toInt() != 0) ownHere++ }
                if (n in 1..(thickR + 1) && ownHere == n) thin++
            }
            if (thin < 0.4 * th) return 0
        }
        if (nFree < 0.5 * th && lone == null) {
            if (near == null) { shy.add(doubleArrayOf(y0 + ly, y0 + base, x0.toDouble(), x1.toDouble())); hwx(); return 2 }
            return hwx()
        }
        hooks(p, lb, I, cover, ww, wh, th)
        // ink inside a letter the line runs through and out of on both sides, off the letter's strokes and by the
        // line (the strike's own width inside an "o"): the pen's, though the line's run (a pixel thick) missed it
        for (pl in placed) {
            val g = glyphs[pl[2]]
            var inL = false; var inR = false
            for (r in pl[1] until min(wh, pl[1] + g.h)) {
                for (c in max(0, pl[0] - 2) until pl[0]) if (own[r * ww + c]) inL = true
                for (c in pl[0] + g.w until min(ww, pl[0] + g.w + 2)) if (own[r * ww + c]) inR = true
            }
            if (!inL || !inR) continue
            for (r in 0 until g.h) for (c in 0 until g.w) {
                if (!g.ring[r * g.w + c]) continue
                val rr = pl[1] + r; val cc = pl[0] + c; val j = rr * ww + cc
                if (I[j] <= 0f || cover[j]) continue
                // (clear of the letter's strokes by a pixel: a bold letter's edge past the bank's thinner one is not)
                var edge = false
                for (dr in -1..1) for (dc in -1..1) { val r2 = r + dr; val c2 = c + dc
                    if (r2 in 0 until g.h && c2 in 0 until g.w && g.bits[r2 * g.w + c2]) edge = true }
                if (edge) continue
                var byLine = false
                for (dr in -2..2) { val r2 = rr + dr; if (r2 in 0 until wh && lb[r2 * ww + cc].toInt() != 0) byLine = true }
                if (byLine) p[j] = true
            }
        }
        // a letter only this line's baseline shows as print is the font's letter whole, pen or not on its
        // strokes (a pixel off its print along the strike is still the letter's)
        val wholeBits = BooleanArray(wn)
        for (pl in whole) {
            val g = glyphs[pl[2]]
            for (r in 0 until g.h) for (c in 0 until g.w) if (g.bits[r * g.w + c]) {
                // on the line, its outline only: a stroke inside it there (an "e"'s crossbar) may be the line
                // itself running through an "o"
                val edge = r == 0 || c == 0 || r == g.h - 1 || c == g.w - 1 || g.ring[r * g.w + c - 1] || g.ring[r * g.w + c + 1] ||
                    (r > 0 && g.ring[(r - 1) * g.w + c]) || (r < g.h - 1 && g.ring[(r + 1) * g.w + c]) ||
                    !g.bits[r * g.w + c - 1] && !g.ring[r * g.w + c - 1] || !g.bits[r * g.w + c + 1] && !g.ring[r * g.w + c + 1]
                for (dr in -1..1) for (dc in -1..1) {
                    val rr = pl[1] + r + dr; val cc = pl[0] + c + dc
                    if (rr !in 0 until wh || cc !in 0 until ww) continue
                    val j = rr * ww + cc
                    if (lb[j].toInt() != 0 && !edge) continue
                    // (1 px of slack off the line where the mask holds print; none on it, nor on the pen beside)
                    if ((dr == 0 && dc == 0) || (lb[j].toInt() == 0 && printMask[(y0 + rr) * W + x0 + cc])) wholeBits[j] = true
                }
            }
        }
        for (j in 0 until wn) if (wholeBits[j] && I[j] > 0) p[j] = false
        peers.add(doubleArrayOf(y0 + ly, y0 + base, x0.toDouble(), x1.toDouble()))
        for (r in 0 until wh) for (c in 0 until ww) {
            val i = (y0 + r) * W + x0 + c; val j = r * ww + c
            if (p[j]) pen[i] = true
            if (cover[j]) prt[i] = true
            if (lb[j].toInt() != 0) lines[i] = true
        }
        // ...all of it back: as print off the line, as print under the pen on it (redrawn at the print's weight)
        for (j in 0 until wn) if (wholeBits[j] && I[j] > 0) {
            val i = (y0 + j / ww) * W + x0 + j % ww
            if (lb[j].toInt() != 0) paint[i] = true else rest[i] = true
        }
        // the letters' strokes the pen runs along (an "e"'s crossbar): print under the pen — of letters that
        // show mostly beside the line (a dash-like letter fitted onto the pen's own end shows nothing there)
        val inLetter = BooleanArray(ww)
        for (pl in placed) {
            val g = glyphs[pl[2]]; var on = 0
            for (r in 0 until g.h) for (c in 0 until g.w) if (g.bits[r * g.w + c] && lb[(pl[1] + r) * ww + pl[0] + c].toInt() != 0) on++
            if (on > 0.7 * g.n) continue
            for (c in pl[0] until pl[0] + g.w) inLetter[c] = true
            for (r in 0 until g.h) for (c in 0 until g.w) {
                val j = (pl[1] + r) * ww + pl[0] + c
                if (g.bits[r * g.w + c] && I[j] > 0 && lb[j].toInt() != 0 && !p[j]) und[(y0 + pl[1] + r) * W + x0 + pl[0] + c] = true
            }
        }
        // ...and between the letters, the line is the pen's alone: no print under it there (the steps before
        // may take a strike's start between a slash and a letter for print through the pen), unless a stroke
        // stands across it (a letter the bank lacks)
        val thick = max(1, Math.rint(ownN.toDouble() / max(1, nCols)).toInt())
        for (r in 0 until wh) for (c in 0 until ww) {
            val j = r * ww + c
            if (inLetter[c] || lb[j].toInt() == 0 || I[j] <= 0f) continue
            var a0 = r; var b0 = r
            while (a0 > 0 && I[(a0 - 1) * ww + c] > 0) a0--
            while (b0 < wh - 1 && I[(b0 + 1) * ww + c] > 0) b0++
            if (b0 - a0 + 1 <= thick + 1) gap[(y0 + r) * W + x0 + c] = true
        }
        return 1
    }
}
