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
 * Handwritten letters the steps before took as print ("see in?" written small at the end of a pen
 * answer, the tail of "birthday" and the "c" of "cake"); the mirror of [WordLetters]:
 *  - a run of print pieces (dark ink, off the rules) unlike any printed letter of the page
 *    (font twin under [TWIN]), gaps under 0.6 text heights;
 *  - handwriting right before the run (within 1.5 text heights) and either right after it or no
 *    print there, and that handwriting outweighs [RATIO] to 1 the other print round the run;
 *  - the run on a blank: its foot on a long rule with no print over most of it (no printed word
 *    underlined, no strike), the rule going on left of it; or right past the blank's end, short,
 *    with pen right after it and reaching down past the rule (a printed word there sits on it);
 *  - most of its pieces not level with printed letters beside them (a printed word right after
 *    the blank is).
 * Runs last, on the mask WordLetters leaves.
 */
object PenLetters {
    @JvmStatic var enabled = true
    @JvmStatic var report = ""
    @JvmStatic var dbg = StringBuilder()

    @JvmStatic var TWIN = 1.01f
    private const val RATIO = 3.0
    private const val NEAR = 1.5
    private const val LINE = 8.0

    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat) {
        report = ""; dbg = StringBuilder()
        if (!enabled) return
        val t0 = System.currentTimeMillis()
        val w = src.cols(); val h = src.rows(); val n = w * h
        val inkM = Mat()
        run {
            val g = Mat(); val bg = Mat()
            Imgproc.cvtColor(src, g, Imgproc.COLOR_BGR2GRAY)
            Imgproc.morphologyEx(g, bg, Imgproc.MORPH_CLOSE, Mat.ones(25, 25, CvType.CV_8U))
            Core.subtract(bg, g, g)
            Imgproc.threshold(g, inkM, 40.0, 255.0, Imgproc.THRESH_BINARY)
            g.release(); bg.release()
        }
        val ink = ByteArray(n); inkM.get(0, 0, ink)
        val rl = ByteArray(n); val hr = ByteArray(n)
        var ruleBox = IntArray(0); var ruleOf = IntArray(0)
        run {
            val len = max(30, max(w, h) / 40)
            val hR = Mat(); val vR = Mat(); val rules = Mat()
            Imgproc.morphologyEx(inkM, hR, Imgproc.MORPH_OPEN, Mat.ones(1, len, CvType.CV_8U))
            Imgproc.morphologyEx(inkM, vR, Imgproc.MORPH_OPEN, Mat.ones(len, 1, CvType.CV_8U))
            hR.get(0, 0, hr)
            // a strike is no blank's rule: drop lines with ink right under most of their length
            val ll = Mat(); val ls = Mat(); val lc = Mat()
            val nl = Imgproc.connectedComponentsWithStats(hR, ll, ls, lc, 8, CvType.CV_32S)
            val lsa = IntArray(nl * 5); ls.get(0, 0, lsa)
            val lla = IntArray(n); ll.get(0, 0, lla)
            val ik = ByteArray(n); inkM.get(0, 0, ik)
            val depth = max(3, max(w, h) / 200)
            val strike = BooleanArray(nl)
            for (l in 1 until nl) {
                val x = lsa[l * 5]; val y = lsa[l * 5 + 1]; val bw = lsa[l * 5 + 2]; val bh = lsa[l * 5 + 3]
                var cols = 0; var inked = 0
                for (xx in x until x + bw) {
                    var yb = -1
                    for (yy in y until y + bh) if (lla[yy * w + xx] == l) yb = yy
                    if (yb < 0) continue
                    cols++
                    var any = false
                    for (yy in yb + 2..min(h - 1, yb + 1 + depth)) if (ik[yy * w + xx].toInt() != 0) { any = true; break }
                    if (any) inked++
                }
                strike[l] = cols > 0 && inked > 0.5 * cols
            }
            for (i in 0 until n) { val l = lla[i]; if (l > 0 && strike[l]) hr[i] = 0 }
            ruleOf = lla; ruleBox = lsa
            listOf(ll, ls, lc).forEach { it.release() }
            Core.bitwise_or(hR, vR, rules); Imgproc.dilate(rules, rules, Mat.ones(3, 3, CvType.CV_8U))
            rules.get(0, 0, rl); listOf(hR, vR, rules).forEach { it.release() }
        }
        inkM.release()
        val hw = ByteArray(n); handwriting.get(0, 0, hw)
        val pr = ByteArray(n); print.get(0, 0, pr)
        val ov = ByteArray(n); overlap.get(0, 0, ov)
        fun on(b: ByteArray, i: Int) = b[i].toInt() != 0
        val pure = BooleanArray(n) { on(pr, it) && !on(hw, it) && on(ink, it) && !on(rl, it) }
        val font = FontProfile.of(pure, w, h)
        val th = font.textH
        // a blank's rule runs for some words (a short line at a word's foot is a pen mark) and has
        // no print over most of it (printed words underlined)
        val nr = ruleBox.size / 5
        val blank = BooleanArray(nr)
        for (l in 1 until nr) {
            val x = ruleBox[l * 5]; val y = ruleBox[l * 5 + 1]; val bw = ruleBox[l * 5 + 2]
            if (bw < 6 * th) continue
            var printed = 0
            for (xx in x until x + bw) {
                for (yy in max(0, y - (1.2 * th).toInt()) until y - 1) if (pure[yy * w + xx]) { printed++; break }
            }
            blank[l] = printed < 0.5 * bw
        }
        for (i in 0 until n) if (hr[i].toInt() != 0 && !blank[ruleOf[i]]) hr[i] = 0
        val pm = Mat(h, w, CvType.CV_8U)
        pm.put(0, 0, ByteArray(n) { if (pure[it]) 1 else 0 })
        val lb = Mat(); val st = Mat(); val ce = Mat()
        val k = Imgproc.connectedComponentsWithStats(pm, lb, st, ce, 8, CvType.CV_32S)
        val sa = IntArray(k * 5); st.get(0, 0, sa)
        val la = IntArray(n); lb.get(0, 0, la)
        val cand = ArrayList<Int>()
        val twin = FloatArray(k)
        for (l in 1 until k) {
            val x = sa[l * 5]; val y = sa[l * 5 + 1]; val bw = sa[l * 5 + 2]; val bh = sa[l * 5 + 3]; val a = sa[l * 5 + 4]
            if (a < 12 || bh > 1.6 * th || bw > 2.5 * th || max(bw, bh) < 0.3 * th) continue
            val sub = lb.submat(Rect(x, y, bw, bh)); val own = Mat()
            Core.compare(sub, Scalar(l.toDouble()), own, Core.CMP_EQ)
            twin[l] = font.twinScore(own)
            sub.release(); own.release()
            if (twin[l] < TWIN) cand.add(l)
        }
        val isCand = BooleanArray(k); for (l in cand) isCand[l] = true
        // printed letters (letter-sized print pieces) and whether a piece is level with those beside
        // it, other than the run's own: top and foot within the line's, as FontProfile.inTextLine
        val letters = (1 until k).filter { sa[it * 5 + 4] >= 12 && sa[it * 5 + 3] >= 0.5 * th && sa[it * 5 + 3] <= 1.6 * th && sa[it * 5 + 2] <= 2.5 * th }
        var lastLine = 0
        fun level(l: Int, run: List<Int>): Boolean {
            val x = sa[l * 5]; val y = sa[l * 5 + 1]; val bw = sa[l * 5 + 2]; val bh = sa[l * 5 + 3]
            val cx = x + bw / 2.0; val cy = y + bh / 2.0
            val line = letters.filter {
                it !in run && abs(sa[it * 5] + sa[it * 5 + 2] / 2.0 - cx) < LINE * th &&
                    abs(sa[it * 5 + 1] + sa[it * 5 + 3] / 2.0 - cy) < 0.6 * th
            }
            lastLine = line.size
            if (line.size < 2) return false
            val tops = line.map { sa[it * 5 + 1] }.sorted(); val bots = line.map { sa[it * 5 + 1] + sa[it * 5 + 3] }.sorted()
            val top = tops[tops.size / 2]; val bot = bots[bots.size / 2]; val tallest = line.maxOf { sa[it * 5 + 3] }
            return y >= top - 0.35 * th && y + bh <= bot + 0.45 * th && bh <= 1.15 * tallest
        }
        cand.sortWith(compareBy({ sa[it * 5] }, { it }))
        val used = BooleanArray(k)
        var runs = 0; var px = 0
        for (c in cand) {
            if (used[c]) continue
            val run = arrayListOf(c); used[c] = true
            val cy = sa[c * 5 + 1] + sa[c * 5 + 3] / 2.0
            while (true) {
                val x1 = run.maxOf { sa[it * 5] + sa[it * 5 + 2] }
                val next = cand.firstOrNull { !used[it] && sa[it * 5] - x1 >= -2 && sa[it * 5] - x1 < 0.6 * th &&
                    abs(sa[it * 5 + 1] + sa[it * 5 + 3] / 2.0 - cy) < 0.5 * th } ?: break
                run.add(next); used[next] = true
            }
            val x0 = run.minOf { sa[it * 5] }; val x1 = run.maxOf { sa[it * 5] + sa[it * 5 + 2] }
            val y0 = run.minOf { sa[it * 5 + 1] }; val y1 = run.maxOf { sa[it * 5 + 1] + sa[it * 5 + 3] }
            val bx0 = max(0, x0 - (NEAR * th).toInt()); val bx1 = min(w, x1 + (NEAR * th).toInt())
            var penL = 0; var penR = 0; var prL = 0; var prR = 0
            for (yy in y0 until y1) for (xx in bx0 until bx1) {
                val i = yy * w + xx
                if (xx >= x0 && xx < x1) continue
                val pen = on(hw, i) && on(ink, i); val p = pure[i] && !isCand[la[i]]
                if (xx < x0) { if (pen) penL++; if (p) prL++ } else { if (pen) penR++; if (p) prR++ }
            }
            // pen right after the run (within half a text height)
            var penNext = 0
            for (yy in y0 until y1) for (xx in x1 until min(w, x1 + (0.5 * th).toInt())) { val i = yy * w + xx; if (on(hw, i) && on(ink, i)) penNext++ }
            // a blank's rule under the run's foot, running on left of it; or the blank ends right
            // before the run and pen goes on past it (the answer spilled over the blank's end)
            // at the run's foot (its pieces' median bottom: a descender reaches past the rule), not
            // through its letters (a strike)
            val foot = run.map { sa[it * 5 + 1] + sa[it * 5 + 3] }.sorted()[(run.size - 1) / 2]
            val band0 = max(y0, foot - (0.25 * th).toInt()); val band1 = min(h - 1, foot + (0.35 * th).toInt())
            fun ruled(c: Int): Boolean { for (yy in band0..band1) if (on(hr, yy * w + c)) return true; return false }
            val under = (x0 until x1).count { ruled(it) }
            val lx0 = max(0, x0 - (0.6 * th).toInt()); val fx0 = max(0, x0 - (1.5 * th).toInt())
            val left = (lx0 until x0).count { ruled(it) }
            val far = (fx0 until x0).count { ruled(it) }
            var ruleY = h
            for (c in fx0 until x0) for (yy in band0..band1) if (on(hr, yy * w + c)) { ruleY = if (ruleY == h) yy else max(ruleY, yy); break }
            val need = 0.3 * th * th / 4
            // a few letters, not a flat crumb of the rule nor a printed line set on it
            val onBlank = x0 > lx0 && prL <= need && x1 - x0 <= 4 * th && y1 - y0 >= 0.4 * th && (under >= 0.5 * (x1 - x0) && left >= 0.8 * (x0 - lx0) ||
                far >= 0.5 * (x0 - fx0) && left > 0 && x1 - x0 <= 1.5 * th && penNext > need && prR <= need &&
                y1 > ruleY + 0.25 * th) &&
                2 * run.count { level(it, run) } < run.size
            val ok = onBlank && penL > need && (penR > need || prR <= need) && penL + penR > RATIO * (prL + prR)
            if (ok || (y0 in 720..760 && x0 in 400..440)) dbg.append("run x%d-%d y%d-%d n%d level %s under %d/%d left %d far %d twin %s penL %d penR %d prL %d prR %d %s\n".format(
                x0, x1, y0, y1, run.size, run.joinToString(",") { val b = level(it, run); "$lastLine${if (b) "+" else ""}" }, under, x1 - x0, left, far, run.joinToString("/") { "%.2f".format(twin[it]) }, penL, penR, prL, prR, if (ok) "PEN" else ""))
            if (!ok) continue
            for (l in run) {
                val x = sa[l * 5]; val y = sa[l * 5 + 1]; val bw = sa[l * 5 + 2]; val bh = sa[l * 5 + 3]
                for (yy in y until y + bh) for (xx in x until x + bw) {
                    val i = yy * w + xx
                    if (la[i] == l) { hw[i] = 255.toByte(); pr[i] = 0; ov[i] = 0; px++ }
                }
            }
            runs++
        }
        handwriting.put(0, 0, hw); print.put(0, 0, pr); overlap.put(0, 0, ov)
        listOf(pm, lb, st, ce).forEach { it.release() }
        report = "penletters: text %.0f px, candidates %d, runs to pen %d (%d px), %d ms\n".format(
            th, cand.size, runs, px, System.currentTimeMillis() - t0)
    }
}
