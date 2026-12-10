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
 * A handwritten answer letter standing alone after a printed line ("several of them. E" in dark
 * purple pen) that the model took for print: in a pen this dark only its tint shows, and the model's
 * call flips with a slight turn of the page. A print piece goes to the handwriting when:
 *  - it is one letter (0.6-1.8 text heights tall, at most 1.6 wide) with no other print beside it
 *    (0.5 text heights left and right, level with it);
 *  - its shape has no twin among the printed letters of the page (a printed option letter has);
 *  - its dark ink has the tint of the page's pen: the handwriting's dark pixels average a clear
 *    tint ([PEN_TINT]), the piece leans the same way by [SHARE] of it and is [OVER_PRINT] above
 *    the print's own chroma. Black pen (as neutral as print) is left alone.
 * Runs after PenLetters, on the first pass only.
 */
object LoneLetters {
    @JvmStatic var enabled = true
    @JvmStatic var report = ""

    private const val DARK_L = 120          // a stroke's core (Lab L)
    private const val PEN_TINT = 5.0        // the page's pen tint (mean a, b of its dark pixels) at least
    private const val SHARE = 0.5           // the piece's tint along the pen's, as a share of it
    private const val OVER_PRINT = 3.0      // the piece's chroma above the print's median
    private const val TWIN = 0.95f

    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat) {
        report = ""
        if (!enabled) return
        val w = src.cols(); val h = src.rows(); val n = w * h
        val la = FloatArray(n); val lbb = FloatArray(n); val lum = IntArray(n)
        run {
            val lab = Mat(); Imgproc.cvtColor(src, lab, Imgproc.COLOR_BGR2Lab)
            val px = ByteArray(n * 3); lab.get(0, 0, px); lab.release()
            for (i in 0 until n) {
                lum[i] = px[i * 3].toInt() and 0xff
                la[i] = (px[i * 3 + 1].toInt() and 0xff) - 128f; lbb[i] = (px[i * 3 + 2].toInt() and 0xff) - 128f
            }
        }
        val hw = ByteArray(n); handwriting.get(0, 0, hw)
        val pr = ByteArray(n); print.get(0, 0, pr)
        val pure = BooleanArray(n) { pr[it].toInt() != 0 && hw[it].toInt() == 0 }
        // the print's chroma and the pen's tint
        var penA = 0.0; var penB = 0.0; var penN = 0
        val printCh = ArrayList<Float>()
        for (i in 0 until n) {
            if (lum[i] >= DARK_L) continue
            if (hw[i].toInt() != 0) { penA += la[i]; penB += lbb[i]; penN++ }
            else if (pure[i] && (i % 3 == 0)) printCh.add(sqrt(la[i] * la[i] + lbb[i] * lbb[i]))
        }
        if (penN < 200 || printCh.size < 200) { report = "loneletters: too little ink\n"; return }
        penA /= penN; penB /= penN
        val tint = sqrt(penA * penA + penB * penB)
        printCh.sort(); val cPrint = printCh[printCh.size / 2].toDouble()
        if (tint < PEN_TINT) { report = String.format(java.util.Locale.US, "loneletters: pen tint %.1f, none\n", tint); return }
        val ua = penA / tint; val ub = penB / tint

        val font = FontProfile.of(pure, w, h)
        val th = font.textH
        val pm = Mat(h, w, CvType.CV_8U); pm.put(0, 0, ByteArray(n) { if (pure[it]) 1 else 0 })
        val lb = Mat(); val st = Mat(); val ce = Mat()
        val k = Imgproc.connectedComponentsWithStats(pm, lb, st, ce, 8, CvType.CV_32S)
        val sa = IntArray(k * 5); st.get(0, 0, sa)
        val lab = IntArray(n); lb.get(0, 0, lab)
        var moved = 0; var px = 0
        val flip = BooleanArray(k)
        for (l in 1 until k) {
            val x = sa[l * 5]; val y = sa[l * 5 + 1]; val bw = sa[l * 5 + 2]; val bh = sa[l * 5 + 3]; val a = sa[l * 5 + 4]
            if (a < 20 || bh < 0.6 * th || bh > 1.8 * th || bw > 1.6 * th) continue
            // alone: no other print level with it, half a text height either side
            val gap = (0.5 * th).toInt()
            var alone = true
            loop@ for (yy in y until y + bh) for (xx in max(0, x - gap) until min(w, x + bw + gap)) {
                val o = lab[yy * w + xx]
                if (o != 0 && o != l) { alone = false; break@loop }
            }
            if (!alone) continue
            // tinted like the pen
            var sA = 0.0; var sB = 0.0; var dn = 0
            for (yy in y until y + bh) for (xx in x until x + bw) {
                val i = yy * w + xx
                if (lab[i] == l && lum[i] < DARK_L) { sA += la[i]; sB += lbb[i]; dn++ }
            }
            if (dn < 10) continue
            sA /= dn; sB /= dn
            val along = sA * ua + sB * ub
            if (along < SHARE * tint || sqrt(sA * sA + sB * sB) < cPrint + OVER_PRINT) continue
            // no printed twin (the bank holds the piece itself: a twin is a second match)
            val sub = lb.submat(Rect(x, y, bw, bh)); val own = Mat()
            Core.compare(sub, Scalar(l.toDouble()), own, Core.CMP_EQ)
            val twins = font.twinCount(own, TWIN, 2)
            sub.release(); own.release()
            if (twins >= 2) continue
            flip[l] = true; moved++; px += a
        }
        if (moved > 0) {
            val ov = ByteArray(n); overlap.get(0, 0, ov)
            for (i in 0 until n) if (flip[lab[i]] && lab[i] != 0) { hw[i] = 255.toByte(); pr[i] = 0; ov[i] = 0 }
            handwriting.put(0, 0, hw); print.put(0, 0, pr); overlap.put(0, 0, ov)
        }
        listOf(pm, lb, st, ce).forEach { it.release() }
        report = String.format(java.util.Locale.US, "loneletters: pen tint %.1f, print chroma %.1f, letters %d (%d px)\n", tint, cPrint, moved, px)
    }
}
