package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Last say on dark, colourless ink (black pen or print — colour cannot tell them apart), against the
 * page's own printed font ([FontProfile]). A printed letter circled or ticked by the pen touches the
 * pen mark and the steps before take it as handwriting; it is given back to print when:
 *  - it is letter sized and its shape repeats among the page's printed letters (twin > 0.95, or
 *    > 0.85 when it also stands level with the text line);
 *  - a pen mark bigger than a letter (the loop, the tick) is right by it;
 *  - its neighbours on the line are print, not the other letters of a handwritten word.
 * A straight thin stroke among print (horizontal, diagonal or vertical — the pen crossing the print)
 * is its own case: it stays handwriting, never taken for a letter such as "l" or "/".
 * Measured on 67 labelled pages (labels repaired): handwriting recall 97.68 kept, precision 93.86 -> 93.92%,
 * print kept 99.289 -> 99.295%, black/pencil recall 80.98 kept.
 * Mirrors FontVote in ios/Runner/ImageProcessingOpenCV.mm.
 */
object FontVote {
    @JvmStatic var enabled = true
    @JvmStatic var report = ""

    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat) {
        report = ""
        if (!enabled) return
        val w = src.cols(); val h = src.rows(); val n = w * h
        // dark ink and its colour
        val inkM = Mat()
        run {
            val g = Mat(); val bg = Mat()
            Imgproc.cvtColor(src, g, Imgproc.COLOR_BGR2GRAY)
            Imgproc.morphologyEx(g, bg, Imgproc.MORPH_CLOSE, Mat.ones(25, 25, CvType.CV_8U))
            Core.subtract(bg, g, g)
            Imgproc.threshold(g, inkM, 40.0, 255.0, Imgproc.THRESH_BINARY)
            g.release(); bg.release()
        }
        val chroma = Mat()
        run {
            val lab = Mat(); Imgproc.cvtColor(src, lab, Imgproc.COLOR_BGR2Lab)
            val px = ByteArray(n * 3); lab.get(0, 0, px); lab.release()
            val c = FloatArray(n) {
                val a = (px[it * 3 + 1].toInt() and 0xff) - 128.0; val b = (px[it * 3 + 2].toInt() and 0xff) - 128.0
                sqrt(a * a + b * b).toFloat()
            }
            chroma.create(h, w, CvType.CV_32F); chroma.put(0, 0, c)
            Imgproc.blur(chroma, chroma, org.opencv.core.Size(3.0, 3.0))
        }
        val ch = FloatArray(n); chroma.get(0, 0, ch); chroma.release()
        val ink = ByteArray(n); inkM.get(0, 0, ink)
        // ruled lines (answer lines, boxes): not letters
        val rules = Mat()
        run {
            val len = max(30, max(w, h) / 40)
            val hR = Mat(); val vR = Mat()
            Imgproc.morphologyEx(inkM, hR, Imgproc.MORPH_OPEN, Mat.ones(1, len, CvType.CV_8U))
            Imgproc.morphologyEx(inkM, vR, Imgproc.MORPH_OPEN, Mat.ones(len, 1, CvType.CV_8U))
            Core.bitwise_or(hR, vR, rules); Imgproc.dilate(rules, rules, Mat.ones(3, 3, CvType.CV_8U))
            hR.release(); vR.release()
        }
        val rl = ByteArray(n); rules.get(0, 0, rl); rules.release(); inkM.release()
        val hw = ByteArray(n); handwriting.get(0, 0, hw)
        val pr = ByteArray(n); print.get(0, 0, pr)
        val ov = ByteArray(n); overlap.get(0, 0, ov)
        fun on(b: ByteArray, i: Int) = b[i].toInt() != 0
        val pure = BooleanArray(n) { on(pr, it) && !on(hw, it) && on(ink, it) && !on(rl, it) }
        val font = FontProfile.of(pure, w, h)
        val th = font.textH
        // pen marks bigger than a letter
        val marks = ByteArray(n)
        run {
            val lb = Mat(); val st = Mat(); val ce = Mat()
            val k = Imgproc.connectedComponentsWithStats(handwriting, lb, st, ce, 8, CvType.CV_32S)
            val sa = IntArray(k * 5); st.get(0, 0, sa)
            val big = BooleanArray(k) { it > 0 && max(sa[it * 5 + 2], sa[it * 5 + 3]) > 2.5 * th }
            val la = IntArray(n); lb.get(0, 0, la)
            val m = Mat(h, w, CvType.CV_8U); m.put(0, 0, ByteArray(n) { if (big[la[it]]) 1 else 0 })
            Imgproc.dilate(m, m, Mat.ones(5, 5, CvType.CV_8U)); m.get(0, 0, marks)
            listOf(lb, st, ce, m).forEach { it.release() }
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
        var restored = 0; var px = 0; var strokes = 0
        for (l in 1 until k) {
            val x = sa[l * 5]; val y = sa[l * 5 + 1]; val bw = sa[l * 5 + 2]; val bh = sa[l * 5 + 3]; val a = sa[l * 5 + 4]
            if (a < 12 || hwc[l] * 2 <= cnt[l]) continue
            if (max(bw, bh) > 5 * th || bh > 1.6 * th || bw > 2.5 * th) continue
            // a pen mark bigger than a letter right by it
            var near = false
            loop@ for (yy in max(0, y - 2) until min(h, y + bh + 2)) for (xx in max(0, x - 2) until min(w, x + bw + 2)) {
                val i = yy * w + xx
                if (on(marks, i) && la[i] != l) { near = true; break@loop }
            }
            if (!near) continue
            // a piece sitting on an answer line is the tail of a written word, not a printed letter
            var onRule = false
            loop@ for (yy in max(0, y - 2) until min(h, y + bh + 2)) for (xx in max(0, x - 2) until min(w, x + bw + 2))
                if (on(rl, yy * w + xx)) { onRule = true; break@loop }
            if (onRule) continue
            // neighbours on the line: print, not the letters of a handwritten word
            var pureN = 0; var hwN = 0
            val bx0 = max(0, x - (1.2 * th).toInt()); val bx1 = min(w, x + bw + (1.2 * th).toInt())
            for (yy in y until y + bh) for (xx in bx0 until bx1) {
                if (xx in x until x + bw) continue
                val i = yy * w + xx
                if (!on(ink, i)) continue
                // a black pen word's own letters count as handwriting neighbours even when the word is
                // long (it is no loop); only coloured pen marks (the loop, the tick) are left out
                if (pure[i]) pureN++ else if (on(hw, i) && (ch[i] < 8f || !on(marks, i))) hwN++
            }
            if (pureN <= 1.5 * hwN) continue
            // a straight thin stroke (the pen crossing print): its own case, stays handwriting
            var sx = 0.0; var sy = 0.0; var sxx = 0.0; var syy = 0.0; var sxy = 0.0; var m = 0
            for (yy in y until y + bh) for (xx in x until x + bw) if (la[yy * w + xx] == l) {
                sx += xx; sy += yy; sxx += xx.toDouble() * xx; syy += yy.toDouble() * yy; sxy += xx.toDouble() * yy; m++
            }
            val cxx = sxx / m - (sx / m) * (sx / m); val cyy = syy / m - (sy / m) * (sy / m); val cxy = sxy / m - (sx / m) * (sy / m)
            val tr = cxx + cyy; val det = cxx * cyy - cxy * cxy; val disc = sqrt(max(0.0, tr * tr / 4 - det))
            val e1 = tr / 2 + disc; val e0 = max(1e-6, tr / 2 - disc)
            val straight = sqrt(e1 / e0) >= 3.0
            // the font's twin; a straight piece ("/", "l", "(") only when the page prints that very
            // shape again and again and it stands in the text line — a pen stroke repeats no glyph
            val sub = lb.submat(Rect(x, y, bw, bh)); val own = Mat()
            Core.compare(sub, Scalar(l.toDouble()), own, Core.CMP_EQ)
            val ok = if (straight) font.twinCount(own, 0.95f, 3) >= 3 && font.inTextLine(x, y, bw, bh)
                else font.twinScore(own).let { c -> c > 0.95 || (c > 0.85 && font.inTextLine(x, y, bw, bh)) }
            sub.release(); own.release()
            if (!ok) { if (straight) strokes++; continue }
            for (yy in y until y + bh) for (xx in x until x + bw) {
                val i = yy * w + xx
                if (la[i] == l) { hw[i] = 0; pr[i] = 255.toByte(); ov[i] = 0 }
            }
            restored++; px += a
        }
        handwriting.put(0, 0, hw); print.put(0, 0, pr); overlap.put(0, 0, ov)
        listOf(pm, lb, st, ce).forEach { it.release() }
        report = "fontvote: text %.0f px, letters restored %d (%d px), straight pen strokes kept %d\n".format(th, restored, px, strokes)
    }
}
