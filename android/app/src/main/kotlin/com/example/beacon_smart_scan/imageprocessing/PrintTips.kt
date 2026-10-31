package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * A printed letter's thin tip the steps before cut off as handwriting (the hook on top of a "6"
 * beside a red pen word): a small handwriting piece that
 *  - is neutral like the print (mean chroma within 5 of it) and dark,
 *  - touches exactly one printed piece, letter sized, and lies over its width,
 *  - makes with it a piece no taller than [TALL] text heights and no wider than one,
 * goes back to print.
 */
object PrintTips {
    @JvmStatic var enabled = true
    @JvmStatic var report = ""

    private const val TALL = 1.3

    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat) {
        report = ""
        if (!enabled) return
        val w = src.cols(); val h = src.rows(); val n = w * h
        val ch = FloatArray(n); val lum = IntArray(n)
        run {
            val lab = Mat(); Imgproc.cvtColor(src, lab, Imgproc.COLOR_BGR2Lab)
            val px = ByteArray(n * 3); lab.get(0, 0, px); lab.release()
            for (i in 0 until n) {
                val a = (px[i * 3 + 1].toInt() and 0xff) - 128.0; val b = (px[i * 3 + 2].toInt() and 0xff) - 128.0
                ch[i] = sqrt(a * a + b * b).toFloat(); lum[i] = px[i * 3].toInt() and 0xff
            }
        }
        val hw = ByteArray(n); handwriting.get(0, 0, hw)
        val pr = ByteArray(n); print.get(0, 0, pr)
        val ov = ByteArray(n); overlap.get(0, 0, ov)
        fun on(b: ByteArray, i: Int) = b[i].toInt() != 0
        val pure = BooleanArray(n) { on(pr, it) && !on(hw, it) && lum[it] < 200 }
        val font = FontProfile.of(pure, w, h)
        val th = font.textH
        var cPrint = 0.0; var cn = 0
        for (i in 0 until n) if (pure[i] && lum[i] < 120) { cPrint += ch[i]; cn++ }
        if (cn < 500) return
        cPrint /= cn
        fun comps(sel: (Int) -> Boolean): Triple<Int, IntArray, IntArray> {
            val m = Mat(h, w, CvType.CV_8U); m.put(0, 0, ByteArray(n) { if (sel(it)) 1 else 0 })
            val lb = Mat(); val st = Mat(); val ce = Mat()
            val k = Imgproc.connectedComponentsWithStats(m, lb, st, ce, 8, CvType.CV_32S)
            val sa = IntArray(k * 5); st.get(0, 0, sa); val la = IntArray(n); lb.get(0, 0, la)
            listOf(m, lb, st, ce).forEach { it.release() }
            return Triple(k, sa, la)
        }
        val (pk, psa, pla) = comps { pure[it] }
        val (hk, hsa, hla) = comps { on(hw, it) && lum[it] < 200 }
        var tips = 0; var px = 0
        for (l in 1 until hk) {
            val x = hsa[l * 5]; val y = hsa[l * 5 + 1]; val bw = hsa[l * 5 + 2]; val bh = hsa[l * 5 + 3]; val a = hsa[l * 5 + 4]
            if (a < 4 || a > 0.35 * th * th || max(bw, bh) > 0.8 * th) continue
            var cs = 0.0; var dark = 0
            val touch = HashSet<Int>()
            for (yy in y until y + bh) for (xx in x until x + bw) {
                val i = yy * w + xx
                if (hla[i] != l) continue
                cs += ch[i]; if (lum[i] < 120) dark++
                for (dy in -1..1) for (dx in -1..1) {
                    val x2 = xx + dx; val y2 = yy + dy
                    if (x2 in 0 until w && y2 in 0 until h) { val p = pla[y2 * w + x2]; if (p > 0) touch.add(p) }
                }
            }
            if (cs / a > cPrint + 5 || dark * 3 < a || touch.size != 1) continue
            val p = touch.first()
            val px0 = psa[p * 5]; val py0 = psa[p * 5 + 1]; val pw = psa[p * 5 + 2]; val ph = psa[p * 5 + 3]
            if (ph < 0.5 * th || ph > 1.2 * th || pw > th) continue
            // over the printed piece's width, and the two together a letter's size
            if (x < px0 - 0.2 * th || x + bw > px0 + pw + 0.2 * th) continue
            val ux0 = min(x, px0); val uy0 = min(y, py0); val ux1 = max(x + bw, px0 + pw); val uy1 = max(y + bh, py0 + ph)
            if (uy1 - uy0 > TALL * th || ux1 - ux0 > th) continue
            for (yy in y until y + bh) for (xx in x until x + bw) {
                val i = yy * w + xx
                if (hla[i] == l) { hw[i] = 0; pr[i] = 255.toByte(); ov[i] = 0; px++ }
            }
            tips++
        }
        handwriting.put(0, 0, hw); print.put(0, 0, pr); overlap.put(0, 0, ov)
        report = "printtips: text %.0f px, print chroma %.1f, tips back %d (%d px)\n".format(th, cPrint, tips, px)
    }
}
