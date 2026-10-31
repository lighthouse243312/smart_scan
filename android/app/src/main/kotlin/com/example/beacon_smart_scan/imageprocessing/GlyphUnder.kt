package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * The part of a printed letter that lies under the pen ("o"'s bottom under a stroke that touches it, an
 * "r"'s arm along a strike): with pen and print one black, the erase takes it with the pen. The page's
 * own clean letters (the bank: wholly print, printed three times or more) are matched on each print
 * piece the pen touches, judged only off the pen:
 *  - the letter holds the piece (90% within 1 px), fits the ink off the pen (85% exact, 97% within 1 px,
 *    10% of ink in its hull and not in it at most), and at least 60% of it lies off the pen;
 *  - the best fit's pixels under the pen are print only where every letter fitting within 2 px as well
 *    holds them too (give or take a pixel): an "e" and an "o" a strike runs through differ only under
 *    it, so neither crossbar nor hole is guessed.
 * Those pixels become print under the pen (the overlap layer: redrawn after the erase at the print's
 * weight). Returns them (for the strike layer to leave), or null.
 * Prototype: ml/session_tools/work/gu.py. Mirrors GlyphUnder in ios/Runner/GlyphUnder.hpp.
 */
object GlyphUnder {
    @JvmStatic var enabled = true
    @JvmStatic var report = ""

    private const val EXACT = 0.85
    private const val HIT = 0.97
    private const val EXTRA = 0.1
    private const val MIN_VIS = 0.6
    private const val LOW_VIS = 0.45
    private const val SURE = 0.95
    private const val ERR_SLACK = 2
    private const val RATE = 0.08

    private class Glyph(val w: Int, val h: Int, val t: Mat, val r: Mat, val rSum: Double, val n: Double, val bits: BooleanArray) {
        /** The letter grown by 1 px, on a box 1 px larger all round. */
        val near = BooleanArray((w + 2) * (h + 2)).also { nb ->
            for (r in 0 until h) for (c in 0 until w) if (bits[r * w + c]) for (dr in 0..2) for (dc in 0..2) nb[(r + dr) * (w + 2) + c + dc] = true
        }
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

    private fun match(img: Mat, t: Mat): FloatArray {
        val r = Mat(); Imgproc.matchTemplate(img, t, r, Imgproc.TM_CCORR)
        val a = FloatArray(r.rows() * r.cols()); r.get(0, 0, a); r.release()
        return a
    }

    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat): Mat? {
        report = ""
        if (!enabled) return null
        val t0 = System.currentTimeMillis()
        val W = src.cols(); val H = src.rows(); val N = W * H
        val inkM = Mat()
        run {
            val g = Mat(); val bg = Mat()
            Imgproc.cvtColor(src, g, Imgproc.COLOR_BGR2GRAY)
            Imgproc.morphologyEx(g, bg, Imgproc.MORPH_CLOSE, Mat.ones(25, 25, CvType.CV_8U))
            Core.subtract(bg, g, g)
            Imgproc.threshold(g, inkM, 60.0, 1.0, Imgproc.THRESH_BINARY)
            g.release(); bg.release()
        }
        val ink = ByteArray(N); inkM.get(0, 0, ink)
        val hw = ByteArray(N); handwriting.get(0, 0, hw)
        val pr = ByteArray(N); print.get(0, 0, pr)
        fun on(b: ByteArray, i: Int) = b[i].toInt() != 0
        val pure = ByteArray(N) { if (on(pr, it) && !on(hw, it) && on(ink, it)) 1 else 0 }
        // text height: the median ink piece
        val lab = Mat(); val st = Mat(); val ce = Mat()
        val nc = Imgproc.connectedComponentsWithStats(inkM, lab, st, ce, 8, CvType.CV_32S)
        val sa = IntArray(nc * 5); st.get(0, 0, sa)
        val la = IntArray(N); lab.get(0, 0, la)
        listOf(lab, st, ce).forEach { it.release() }
        val hs = (1 until nc).filter { sa[it * 5 + 4] >= 15 && sa[it * 5 + 3] < H / 20.0 }.map { sa[it * 5 + 3] }.sorted()
        if (hs.isEmpty()) { inkM.release(); return null }
        val th = hs[hs.size / 2]
        // the bank: letter-sized ink pieces wholly print that the page prints three times or more
        class Cand(val w: Int, val h: Int, val v: FloatArray, val m: Mat)
        val cand = ArrayList<Cand>()
        for (k in 1 until nc) {
            val x = sa[k * 5]; val y = sa[k * 5 + 1]; val bw = sa[k * 5 + 2]; val bh = sa[k * 5 + 3]; val a = sa[k * 5 + 4]
            if (a < 12 || bh < 0.4 * th || bh > 1.7 * th || bw > 2.2 * th) continue
            var cnt = 0; var pc = 0
            for (yy in y until y + bh) for (xx in x until x + bw) {
                val i = yy * W + xx
                if (la[i] != k) continue
                cnt++; if (pure[i].toInt() != 0) pc++
            }
            if (pc < 0.98 * cnt) continue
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
        val glyphs = bank.map { c ->
            val t = Mat(); c.m.convertTo(t, CvType.CV_32F)
            val hull = Mat.zeros(c.h, c.w, CvType.CV_8U)
            val cs = ArrayList<MatOfPoint>(); Imgproc.findContours(c.m.clone(), cs, Mat(), Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
            val pts = cs.flatMap { it.toList() }
            val all = MatOfPoint(*pts.toTypedArray()); val hi = org.opencv.core.MatOfInt(); org.opencv.geometry.Geometry.convexHull(all, hi)
            val hp = MatOfPoint(*hi.toArray().map { pts[it] }.toTypedArray())
            Imgproc.fillPoly(hull, listOf(hp), Scalar(1.0))
            val rr = Mat(); Core.subtract(hull, c.m, rr); Core.max(rr, Scalar(0.0), rr); rr.convertTo(rr, CvType.CV_32F)
            val mb = ByteArray(c.w * c.h); c.m.get(0, 0, mb)
            hull.release(); hi.release(); all.release(); hp.release()
            Glyph(c.w, c.h, t, rr, max(1.0, Core.sumElems(rr).`val`[0]), Core.sumElems(t).`val`[0], BooleanArray(mb.size) { mb[it].toInt() != 0 })
        }
        cand.forEach { it.m.release() }
        if (glyphs.isEmpty()) { inkM.release(); report = "glyphunder: no bank\n"; return null }
        // the pen and 1 px round it: what is judged off the pen
        val penD = ByteArray(N)
        run { val d = Mat(); Imgproc.dilate(handwriting, d, Mat.ones(3, 3, CvType.CV_8U)); d.get(0, 0, penD); d.release() }
        val pm = Mat(H, W, CvType.CV_8U); pm.put(0, 0, pure)
        val pl = Mat(); val pst = Mat(); val pce = Mat()
        val np = Imgproc.connectedComponentsWithStats(pm, pl, pst, pce, 8, CvType.CV_32S)
        val ps = IntArray(np * 5); pst.get(0, 0, ps)
        val pla = IntArray(N); pl.get(0, 0, pla)
        listOf(pm, pl, pst, pce).forEach { it.release() }
        val out = ByteArray(N)
        val todo = (1 until np).filter { k ->
            val x = ps[k * 5]; val y = ps[k * 5 + 1]; val w = ps[k * 5 + 2]; val h = ps[k * 5 + 3]; val a = ps[k * 5 + 4]
            if (a < 6 || h > 1.8 * th || w > 3 * th) return@filter false
            var touch = false
            for (yy in y until y + h) for (xx in x until x + w) { val i = yy * W + xx; if (pla[i] == k && on(penD, i)) touch = true }
            touch
        }
        // the pieces are judged apart, each writing only its own letter's pixels: across the cores
        val found = java.util.concurrent.ConcurrentLinkedQueue<IntArray>()
        val pool = java.util.concurrent.Executors.newFixedThreadPool(max(1, Runtime.getRuntime().availableProcessors() - 1))
        try { pool.invokeAll(todo.map { k -> java.util.concurrent.Callable { piece(k, ps, pla, ink, hw, penD, glyphs, th, W, H)?.let { found.add(it) } } }) }
        finally { pool.shutdown() }
        var pieces = 0; var px = 0
        for (f in found) { var any = false; for (i in f) if (out[i].toInt() == 0) { out[i] = 1; px++; any = true }; if (any) pieces++ }
        glyphs.forEach { it.t.release(); it.r.release() }
        inkM.release()
        report = "glyphunder: text %d px, bank %d letters, pieces %d, under pen %d px, %d ms\n".format(th, glyphs.size, pieces, px, System.currentTimeMillis() - t0)
        if (px == 0) return null
        val ov = ByteArray(N); overlap.get(0, 0, ov)
        for (i in 0 until N) if (out[i].toInt() != 0) ov[i] = 255.toByte()
        overlap.put(0, 0, ov)
        return Mat(H, W, CvType.CV_8U).also { it.put(0, 0, ByteArray(N) { i -> if (out[i].toInt() != 0) 255.toByte() else 0 }) }
    }

    /** One print piece the pen touches: its letter's pixels under the pen (page indices), or null. */
    private fun piece(k: Int, ps: IntArray, pla: IntArray, ink: ByteArray, hw: ByteArray, penD: ByteArray, glyphs: List<Glyph>, th: Int, W: Int, H: Int): IntArray? {
        fun on(b: ByteArray, i: Int) = b[i].toInt() != 0
        val x = ps[k * 5]; val y = ps[k * 5 + 1]; val w = ps[k * 5 + 2]; val h = ps[k * 5 + 3]
        // a piece the pen cut off its letter (an "m"'s leg under a strike along its top): room for the whole letter
        val p = (0.4 * th).toInt() + 2; val px = th + 2
        val x0 = max(0, x - px); val y0 = max(0, y - p); val x1 = min(W, x + w + px); val y1 = min(H, y + h + p)
        val ww = x1 - x0; val wh = y1 - y0; val wn = ww * wh
        val ib = BooleanArray(wn); val off = BooleanArray(wn); val piece = BooleanArray(wn)
        for (r in 0 until wh) for (c in 0 until ww) {
            val i = (y0 + r) * W + x0 + c; val j = r * ww + c
            ib[j] = on(ink, i); off[j] = !on(penD, i); piece[j] = pla[i] == k
        }
        val pn = piece.count { it }
        fun mat(f: (Int) -> Float): Mat { val m = Mat(wh, ww, CvType.CV_32F); m.put(0, 0, FloatArray(wn) { f(it) }); return m }
        val cM = mat { if (off[it]) 1f else 0f }
        val ieM = mat { if (off[it] && ib[it]) 1f else 0f }
        val idM = Mat(); run { val iM = mat { if (ib[it]) 1f else 0f }; Imgproc.dilate(iM, idM, Mat.ones(3, 3, CvType.CV_8U)); iM.release() }
        Core.multiply(idM, cM, idM)
        // hits: (error off the pen, x, y, glyph)
        val hits = ArrayList<IntArray>()
        for ((gi, g) in glyphs.withIndex()) {
            // the letter holds the piece and shows 60% or more beside the pen (the piece, mostly)
            if (g.h > wh || g.w > ww || g.h < h - 2 || g.w < w - 2 || g.n < 0.8 * pn || g.n > 6 * pn) continue
            val rc = ww - g.w + 1
            val den = match(cM, g.t); val ex = match(ieM, g.t)
            val hd = match(idM, g.t); val xt = match(ieM, g.r)
            // (less of it beside the pen when what shows fits all but exactly: a strike along an "m"'s arches)
            fun vis(i: Int, d: Double) = den[i] >= MIN_VIS * g.n || (den[i] >= LOW_VIS * g.n && ex[i] / d >= SURE)
            if (den.indices.none { vis(it, max(den[it].toDouble(), 1.0)) && ex[it] / max(den[it].toDouble(), 1.0) >= EXACT }) continue
            for (i in den.indices) {
                val d = max(den[i].toDouble(), 1.0)
                if (!vis(i, d) || ex[i] / d < EXACT || hd[i] / d < HIT || xt[i] / g.rSum > EXTRA) continue
                val gx = i % rc; val gy = i / rc
                // the letter holds the piece (within 1 px); its error: off the pen and within 1 px of it,
                // letter ink the image lacks and image ink the letter lacks
                var held = 0; var err = 0
                for (r in -1..g.h) for (c in -1..g.w) {
                    val wr = gy + r; val wc = gx + c
                    if (wr !in 0 until wh || wc !in 0 until ww || !g.near[(r + 1) * (g.w + 2) + c + 1]) continue
                    val j = wr * ww + wc
                    val inG = r in 0 until g.h && c in 0 until g.w && g.bits[r * g.w + c]
                    if (piece[j]) held++
                    if (off[j] && inG != ib[j]) err++
                }
                if (held < 0.9 * pn) continue
                hits.add(intArrayOf(err, gx, gy, gi))
            }
        }
        listOf(cM, ieM, idM).forEach { it.release() }
        if (hits.isEmpty()) return null
        val me = hits.minOf { it[0] }
        // (a bigger letter misses more pixels by the count: as well is within 2 px, or as few per its size)
        val close = hits.filter { it[0] <= me + ERR_SLACK || it[0] <= RATE * glyphs[it[3]].n }
        // a bigger letter fitting as well goes before the closest only for ink beside the pen it holds and that
        // one lacks (an "m"'s other legs over the "l" one leg fits; a "t"'s crossbar along a strike over an
        // "l" is no such ink); of those, the biggest and the ones its size. Close fits still agree only where
        // all hold ink (an "e" and an "o" a strike runs through)
        val b1 = hits.minByOrNull { it[0] }!!
        fun extra(b: IntArray, a: IntArray): Int {
            val gb = glyphs[b[3]]; val ga = glyphs[a[3]]; var n = 0
            for (r in 0 until gb.h) for (c in 0 until gb.w) {
                if (!gb.bits[r * gb.w + c]) continue
                val wr = b[2] + r; val wc = b[1] + c; val j = wr * ww + wc
                if (!ib[j] || !off[j]) continue
                val ar = wr - a[2] + 1; val ac = wc - a[1] + 1
                if (ar in 0 until ga.h + 2 && ac in 0 until ga.w + 2 && ga.near[ar * (ga.w + 2) + ac]) continue
                n++
            }
            return n
        }
        val wider = close.filter { glyphs[it[3]].n >= 1.15 * glyphs[b1[3]].n && extra(it, b1) >= 2 }
        val best = if (wider.isEmpty()) close.filter { it[0] <= me + ERR_SLACK }
            else { val big = wider.maxOf { glyphs[it[3]].n }; wider.filter { glyphs[it[3]].n >= 0.85 * big } }
        // the best fit's pixels that every other close fit holds too, give or take a pixel
        val b0 = best.minByOrNull { it[0] }!!
        val g0 = glyphs[b0[3]]
        val res = ArrayList<Int>()
        for (r in 0 until g0.h) for (c in 0 until g0.w) {
            if (!g0.bits[r * g0.w + c]) continue
            val wr = b0[2] + r; val wc = b0[1] + c; val j = wr * ww + wc; val i = (y0 + wr) * W + x0 + wc
            if (!ib[j] || !on(hw, i)) continue
            val all = best.all { b ->
                val g = glyphs[b[3]]; val nr = wr - b[2] + 1; val nc = wc - b[1] + 1
                nr in 0 until g.h + 2 && nc in 0 until g.w + 2 && g.near[nr * (g.w + 2) + nc]
            }
            if (all) res.add(i)
        }
        return if (res.isEmpty()) null else res.toIntArray()
    }
}
