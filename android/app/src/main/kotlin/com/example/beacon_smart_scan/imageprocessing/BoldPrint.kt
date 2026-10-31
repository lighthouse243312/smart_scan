package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * A bold printed letter the detectors took for black pen (a question's "8." with a red tick touching it):
 * printed strokes keep one width, and a bold face's width is its own — far thicker than the pen's, and the
 * same as the page's other bold letters of its size ("5.", "6.", "9." down the margin). A colourless piece
 * called handwriting, letter sized, whose stroke is [THICK] times the pen's, [BOLD] times the ordinary print's, and as thick as at least
 * [KIN] printed pieces of about its height down the same margin, with its full stop beside it (a question's
 * number among the others), standing on the foot of the printed letters along its row, is print — the full
 * stop too.
 * Stroke width: at each point of the stroke's middle (ridge of the distance to paper), the ink in a small
 * window (darkness summed) over the length of middle in it — sub-pixel at a phone's resolution.
 * Prototype: ml/session_tools/work/evenness.py. Mirrors BoldPrint in ios/Runner/BoldPrint.hpp.
 */
object BoldPrint {
    @JvmStatic var enabled = true
    @JvmStatic var report = ""
    @JvmStatic var dbg = StringBuilder()
    /** The piece's stroke is at least this many times the pen's... */
    private const val THICK = 1.6
    /** ...and this many times the page's ordinary print (a bold face, not a thick pen on a thin-pen page). */
    private const val BOLD = 1.5
    /** ...and as thick (within [SAME]) as this many printed pieces of its height (within 15%). */
    private const val KIN = 2
    private const val SAME = 0.3
    /** Window radius of the width measure (pixels). */
    private const val R = 3

    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat) {
        report = ""; dbg.setLength(0)
        if (!enabled) return
        val w = src.cols(); val h = src.rows(); val n = w * h
        val t = ArrayList<Mat>()
        fun own(m: Mat): Mat { t.add(m); return m }
        try {
            val g = own(Mat()); Imgproc.cvtColor(src, g, Imgproc.COLOR_BGR2GRAY)
            val bg = own(Mat()); Imgproc.morphologyEx(g, bg, Imgproc.MORPH_CLOSE, own(Mat.ones(25, 25, CvType.CV_8U)))
            val gb = ByteArray(n); g.get(0, 0, gb); val bb = ByteArray(n); bg.get(0, 0, bb)
            // darkness 0..1 against the paper, the page's darkest ink as 1
            val gs = IntArray(256); for (v in gb) gs[v.toInt() and 0xff]++
            var p1 = 0; run { var acc = 0; for (v in 0 until 256) { acc += gs[v]; if (acc >= n / 100) { p1 = v; break } } }
            val dark = FloatArray(n) { val b = bb[it].toInt() and 0xff; val v = gb[it].toInt() and 0xff; ((b - v).toFloat() / max(1, b - p1)).coerceIn(0f, 1f) }
            val ink = BooleanArray(n) { dark[it] > 0.3f }
            val hw = ByteArray(n); handwriting.get(0, 0, hw)
            val pr = ByteArray(n); print.get(0, 0, pr)
            val pure = BooleanArray(n) { pr[it].toInt() != 0 && hw[it].toInt() == 0 }
            // colourless: within the print's own chroma
            val neutral = BooleanArray(n)
            run {
                val lab = own(Mat()); Imgproc.cvtColor(src, lab, Imgproc.COLOR_BGR2Lab)
                val px = ByteArray(n * 3); lab.get(0, 0, px)
                val ch = FloatArray(n) { val a = (px[it * 3 + 1].toInt() and 0xff) - 128.0; val b = (px[it * 3 + 2].toInt() and 0xff) - 128.0; sqrt(a * a + b * b).toFloat() }
                val hist = IntArray(512); var cnt = 0
                for (i in 0 until n) if (pure[i] && ink[i]) { hist[min(511, (ch[i] * 2).toInt())]++; cnt++ }
                var cPrint = 2.0; var acc = 0
                for (b in hist.indices) { acc += hist[b]; if (acc * 2 >= cnt) { cPrint = b / 2.0; break } }
                for (i in 0 until n) neutral[i] = ch[i] <= cPrint + 5   // (a dark blue or red pen stays out)
            }
            // the width along the stroke's middle
            val inkM = own(Mat(h, w, CvType.CV_8U)); inkM.put(0, 0, ByteArray(n) { if (ink[it]) 1 else 0 })
            val dt = own(Mat()); Imgproc.distanceTransform(inkM, dt, org.opencv.geometry.Geometry.DIST_L2, 5)
            val dm = own(Mat()); Imgproc.dilate(dt, dm, own(Mat.ones(3, 3, CvType.CV_8U)))
            val dtA = FloatArray(n); dt.get(0, 0, dtA); val dmA = FloatArray(n); dm.get(0, 0, dmA)
            val ridge = FloatArray(n) { if (dtA[it] > 0f && dtA[it] >= dmA[it]) 1f else 0f }
            val inkDark = FloatArray(n) { if (ink[it]) dark[it] else 0f }
            fun box(a: FloatArray): FloatArray {
                val m = own(Mat(h, w, CvType.CV_32F)); m.put(0, 0, a)
                val o = own(Mat()); Imgproc.boxFilter(m, o, -1, Size(2.0 * R + 1, 2.0 * R + 1), org.opencv.core.Point(-1.0, -1.0), false, Core.BORDER_CONSTANT)
                val r = FloatArray(n); o.get(0, 0, r); return r
            }
            val A = box(inkDark); val L = box(ridge)
            // pieces of colourless ink
            val pm = own(Mat(h, w, CvType.CV_8U)); pm.put(0, 0, ByteArray(n) { if (ink[it] && neutral[it]) 1 else 0 })
            val lb = own(Mat()); val st = own(Mat()); val ce = own(Mat())
            val nc = Imgproc.connectedComponentsWithStats(pm, lb, st, ce, 8, CvType.CV_32S)
            val sa = IntArray(nc * 5); st.get(0, 0, sa); val la = IntArray(n); lb.get(0, 0, la)
            val area = IntArray(nc); val hwN = IntArray(nc); val prN = IntArray(nc)
            val widths = Array(nc) { ArrayList<Float>() }
            for (i in 0 until n) {
                val l = la[i]; if (l == 0) continue
                area[l]++; if (hw[i].toInt() != 0) hwN[l]++; if (pure[i]) prN[l]++
                if (ridge[i] > 0f && L[i] >= R) widths[l].add(A[i] / L[i])
            }
            fun median(v: List<Float>): Float = v.sorted()[v.size / 2]
            val width = FloatArray(nc) { if (widths[it].size >= 8) median(widths[it]) else 0f }
            fun hgt(l: Int) = sa[l * 5 + 3]
            val printed = (1 until nc).filter { area[it] >= 30 && prN[it] >= 0.8 * area[it] && width[it] > 0f }
            val pens = (1 until nc).filter { area[it] >= 30 && hwN[it] >= 0.8 * area[it] && width[it] > 0f }
            if (printed.size < 20 || pens.isEmpty()) return
            val textH = median(printed.map { hgt(it).toFloat() })
            val penW = median(pens.map { width[it] })
            val printW = median(printed.map { width[it] })
            // a question's number: a full stop right after it on its foot, and no printed letter just left of it on
            // its row (it opens its line)
            fun stopsAfter(l: Int): List<Int> {
                val x1 = sa[l * 5] + sa[l * 5 + 2]; val foot = sa[l * 5 + 1] + hgt(l)
                return (1 until nc).filter { q ->
                    q != l && area[q] <= 0.15 * textH * textH && sa[q * 5 + 3] <= 0.4 * textH &&
                        sa[q * 5] >= x1 - 1 && sa[q * 5] <= x1 + 0.6 * textH && abs(sa[q * 5 + 1] + sa[q * 5 + 3] - foot) <= 0.3 * textH
                }
            }
            fun opensLine(l: Int): Boolean {
                val x0 = sa[l * 5]; val y0 = sa[l * 5 + 1]; val y1 = y0 + hgt(l)
                return printed.none { it != l && sa[it * 5] + sa[it * 5 + 2] <= x0 && sa[it * 5] + sa[it * 5 + 2] >= x0 - 2 * textH &&
                    min(y1, sa[it * 5 + 1] + hgt(it)) - max(y0, sa[it * 5 + 1]) > 0.5 * min(hgt(l), hgt(it)) }
            }
            val numbered = printed.filter { opensLine(it) && stopsAfter(it).isNotEmpty() }.toSet()
            val flip = BooleanArray(nc)
            var letters = 0
            for (l in (1 until nc)) {
                val ph = hgt(l); val pw = sa[l * 5 + 2]
                if (l !in pens) continue
                if (ph < 0.7 * textH || ph > 1.4 * textH || pw > 1.5 * textH) continue
                // bold: thicker than the pen and than the page's ordinary print alike — or a number of the page's
                // ordinary print in its column ("6." the pen's "have" ran into, between the printed "5." and "8.")
                // (either way its column's printed numbers are as thick as it: below)
                // kin in the page's layout: down the same margin (a question's number among the others) — a thick
                // pen letter has bold print of its size somewhere, even on its own line ("8. happy"), not there
                val px0 = sa[l * 5]
                if (!opensLine(l)) continue
                val kin = numbered.count {
                    // (its height within a quarter, or the others taller by up to a third: the pen crossing it or a
                    // pale stroke may have taken its edge — a faint "6" without its top)
                    (abs(hgt(it) - ph) <= 0.25 * ph || (hgt(it) > ph && hgt(it) <= 1.45 * ph)) &&
                        abs(width[it] - width[l]) <= SAME * width[l] && abs(sa[it * 5] - px0) <= 0.3 * textH
                }
                if (kin < KIN) continue
                val stop = stopsAfter(l)
                if (stop.isEmpty()) continue
                // its foot on its line's: the printed letters along its row (where there are any) stand on the same
                // foot — a pen stroke the size of a number sits wherever the hand put it
                run {
                    val y0 = sa[l * 5 + 1]; val foot = y0 + ph
                    val row = printed.filter { it != l && sa[it * 5] > sa[l * 5] + pw && sa[it * 5] < sa[l * 5] + 20 * textH &&
                        hgt(it) >= 0.5 * textH && min(foot, sa[it * 5 + 1] + hgt(it)) - max(y0, sa[it * 5 + 1]) > 0.5 * min(ph, hgt(it)) }
                    if (row.size >= 3) {
                        val f = row.map { sa[it * 5 + 1] + hgt(it) }.sorted()[row.size / 2]
                        if (abs(f - foot) > 0.2 * textH) return@run null
                    }
                    Unit
                } ?: continue
                flip[l] = true; letters++
                for (q in stop) if (hwN[q] >= 0.5 * area[q]) flip[q] = true
            }
            if (letters == 0) { report = "boldprint: pen %.1f px, none\n".format(penW); return }
            val ov = ByteArray(n); overlap.get(0, 0, ov)
            var px = 0
            for (i in 0 until n) if (flip[la[i]]) { hw[i] = 0; pr[i] = 255.toByte(); ov[i] = 0; px++ }
            handwriting.put(0, 0, hw); print.put(0, 0, pr); overlap.put(0, 0, ov)
            report = "boldprint: pen %.1f px, %d letters (%d px)\n".format(penW, letters, px)
        } finally { t.forEach { it.release() } }
    }
}
