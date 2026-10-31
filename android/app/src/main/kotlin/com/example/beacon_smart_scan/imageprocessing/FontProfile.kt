package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * The page's printed font, learnt from the ink the mask calls pure print: the text height and the
 * printed letters' boxes (for the text-line test) and a bank of their shapes (for the twin test).
 * Measured on 30 labelled pages (26.5k print pieces, 1.4k pen pieces):
 *  - a piece whose exact shape occurs again among the printed letters (same size within 10-15%,
 *    16x16 shape correlation > 0.95) is print 99.8% of the time (9623 print / 19 pen) — a font
 *    prints the same letter identically, a hand never writes it twice the same;
 *  - a body-size piece with printed letters level with it beside it is print 84% / pen 17%.
 * Neither says a piece is pen: lone print (headings, pictures, frames) is common.
 */
class FontProfile private constructor(
    val textH: Double,
    private val letters: List<IntArray>,
    private val bank: List<Glyph>,
) {
    private class Glyph(val w: Int, val h: Int, val v: FloatArray)

    /**
     * Whether the piece (x, y, w, h) sits in the line of the printed letters beside it; its top may
     * stand [up] text heights above theirs (an ascender).
     */
    fun inTextLine(x: Int, y: Int, w: Int, h: Int, up: Double = 0.35): Boolean {
        // a flat stroke longer than a letter is a pen underline or dash, not a printed letter
        if (h < 0.3 * textH && w > 0.8 * textH) return false
        val cx = x + w / 2.0; val cy = y + h / 2.0
        val line = letters.filter {
            val dx = abs(it[0] + it[2] / 2.0 - cx)
            dx > 0 && dx < 3 * textH && abs(it[1] + it[3] / 2.0 - cy) < 0.6 * textH
        }
        if (line.size < 2) return false
        val tops = line.map { it[1] }.sorted(); val bots = line.map { it[1] + it[3] }.sorted()
        val top = tops[tops.size / 2]; val bot = bots[bots.size / 2]; val tallest = line.maxOf { it[3] }
        return y >= top - up * textH && y + h <= bot + 0.45 * textH && h <= 1.15 * tallest
    }

    /** Whether the piece [mask] (CV_8U, its own box, nonzero = ink) has a twin among the printed letters. */
    fun hasTwin(mask: Mat): Boolean {
        val w = mask.cols(); val h = mask.rows()
        if (w < 3 || h < 3) return false
        val v = shape(mask)
        for (g in bank) {
            if (abs(g.h - h) > 0.1 * h || abs(g.w - w) > 0.15 * maxOf(w, 3)) continue
            var dot = 0f
            for (i in v.indices) dot += v[i] * g.v[i]
            if (dot > 0.95f) return true
        }
        return false
    }

    /** Best shape match (0..1) of the piece [mask] among printed letters of about its size (15% / 20%). */
    fun twinScore(mask: Mat): Float {
        val w = mask.cols(); val h = mask.rows()
        if (w < 3 || h < 3) return 0f
        val v = shape(mask); var best = 0f
        for (g in bank) {
            if (abs(g.h - h) > 0.15 * h + 1 || abs(g.w - w) > 0.2 * w + 1) continue
            var dot = 0f
            for (i in v.indices) dot += v[i] * g.v[i]
            if (dot > best) best = dot
        }
        return best
    }

    /** How many printed letters of about the piece's size match its shape above [min] (stops at [cap]). */
    fun twinCount(mask: Mat, min: Float, cap: Int): Int {
        val w = mask.cols(); val h = mask.rows()
        if (w < 3 || h < 3) return 0
        val v = shape(mask); var c = 0
        for (g in bank) {
            if (abs(g.h - h) > 0.15 * h + 1 || abs(g.w - w) > 0.2 * w + 1) continue
            var dot = 0f
            for (i in v.indices) dot += v[i] * g.v[i]
            if (dot > min && ++c >= cap) break
        }
        return c
    }

    /** [inTextLine] or [hasTwin]: the piece is a printed letter. */
    fun isPrintLetter(x: Int, y: Int, w: Int, h: Int, mask: Mat): Boolean = inTextLine(x, y, w, h) || hasTwin(mask)

    companion object {
        private const val N = 16

        private fun shape(mask: Mat): FloatArray {
            val f = Mat(); mask.convertTo(f, CvType.CV_32F)
            val s = Mat(); Imgproc.resize(f, s, Size(N.toDouble(), N.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            val v = FloatArray(N * N); s.get(0, 0, v); f.release(); s.release()
            var n = 0f; for (x in v) n += x * x
            n = sqrt(n) + 1e-6f
            for (i in v.indices) v[i] /= n
            return v
        }

        /** From [pure]: pure print (print, not handwriting), one flag per pixel of a [w] x [h] page. */
        fun of(pure: BooleanArray, w: Int, h: Int): FontProfile {
            val n = w * h
            val m = Mat(h, w, CvType.CV_8U); m.put(0, 0, ByteArray(n) { if (pure[it]) 1 else 0 })
            val lb = Mat(); val st = Mat(); val ce = Mat()
            val k = Imgproc.connectedComponentsWithStats(m, lb, st, ce, 8, CvType.CV_32S)
            val sa = IntArray(k * 5); st.get(0, 0, sa)
            val hs = ArrayList<Int>()
            for (l in 1 until k) if (sa[l * 5 + 4] >= 20 && sa[l * 5 + 3] < h / 20) hs.add(sa[l * 5 + 3])
            hs.sort()
            val textH = if (hs.isEmpty()) 20.0 else hs[hs.size / 2].toDouble()
            val letters = ArrayList<IntArray>(); val bank = ArrayList<Glyph>()
            for (l in 1 until k) {
                val x = sa[l * 5]; val y = sa[l * 5 + 1]; val bw = sa[l * 5 + 2]; val bh = sa[l * 5 + 3]; val a = sa[l * 5 + 4]
                if (a < 8 || bh > 1.6 * textH) continue
                letters.add(intArrayOf(x, y, bw, bh))
                if (a < 30 || bw < 3 || bh < 3 || bank.size >= 4000) continue
                val sub = lb.submat(Rect(x, y, bw, bh)); val own = Mat()
                org.opencv.core.Core.compare(sub, org.opencv.core.Scalar(l.toDouble()), own, org.opencv.core.Core.CMP_EQ)
                bank.add(Glyph(bw, bh, shape(own))); sub.release(); own.release()
            }
            listOf(m, lb, st, ce).forEach { it.release() }
            return FontProfile(textH, letters, bank)
        }
    }
}
