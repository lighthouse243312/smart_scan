package com.example.beacon_smart_scan.imageprocessing

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * A pen loop drawn round a printed answer ("(is) / are") touches its letters and makes one ink piece
 * with them, so the steps that vote per piece take it whole: the letters are erased with the loop,
 * or the loop stays with the letters. The loop is peeled off by shape instead:
 *  - the piece is closed: filling it leaves a wide hole (wider than a letter's counter) and the
 *    filled shape stands taller than the text line;
 *  - the loop is its outer layer, as thick as the pen measures at the outer edge, running round
 *    most of the outline and lying between the outside and the hole (a letter touching the loop
 *    from outside is on the outline too, but far from the hole);
 *  - its outline is round: a printed box has straight sides;
 *  - what it encloses is print (the mask's print layer has most of it, about a text line tall) —
 *    a black pen word's own closed letters are no circled print.
 * The loop becomes handwriting; the letters inside, print. Coloured pen is left out first: the colour
 * steps settle it, and the loop is found on the black ink.
 * Only the loop's biggest hole counts: the closing also seals small gaps between the loop and letters
 * touching it from outside, and those letters ("B.|eca") were taken for rim. Letters touching the loop
 * from outside, once the rim is off, are print when they are the page's printed letters in its text line.
 * Measured on 67 labelled pages (phone, 1600 px): handwriting recall 97.63729 -> 97.64484%,
 * precision 94.18072 -> 94.45138%, print kept 99.315788 -> 99.336303%, no page worse.
 * Not yet on iOS (ios/Runner has no LoopPeel).
 */
object LoopPeel {
    @JvmStatic var enabled = true
    /** Dev switch (InkHarness `-e loopout 0`): letters touching the loop from outside. */
    @JvmStatic var outside = true
    /** Dev switch (InkHarness `-e bighole 0`): the loop's hole is its biggest hole only. */
    @JvmStatic var bigHole = true
    @JvmStatic var report = ""
    @JvmStatic var dbg = StringBuilder()
    private const val OUTSIDE_TWIN = 0.92f
    /** A piece inside the loop is a printed letter at this likeness to the page's letters. */
    private const val INNER_TWIN = 0.84f
    /** A loop the detectors did not see as pen stands out of its printed line by this many text heights, above and below. */
    private const val LINE_OUT = 0.2
    /** ...and at least this share of it the detectors already call handwriting. */
    private const val LINE_OUT_PEN = 0.03

    fun apply(src: Mat, handwriting: Mat, print: Mat, overlap: Mat) {
        report = ""
        if (!enabled) return
        val w = src.cols(); val h = src.rows(); val n = w * h
        val hw = ByteArray(n); handwriting.get(0, 0, hw)
        val pr = ByteArray(n); print.get(0, 0, pr)
        val ov = ByteArray(n); overlap.get(0, 0, ov)
        val pure = BooleanArray(n) { pr[it].toInt() != 0 && hw[it].toInt() == 0 }
        // dark ink, coloured pen left out
        val ink = Mat()
        val neutral = BooleanArray(n)
        run {
            val g = Mat(); val bg = Mat()
            Imgproc.cvtColor(src, g, Imgproc.COLOR_BGR2GRAY)
            Imgproc.morphologyEx(g, bg, Imgproc.MORPH_CLOSE, Mat.ones(25, 25, CvType.CV_8U))
            Core.subtract(bg, g, g)
            Imgproc.threshold(g, ink, 40.0, 1.0, Imgproc.THRESH_BINARY)
            g.release(); bg.release()
            val lab = Mat(); Imgproc.cvtColor(src, lab, Imgproc.COLOR_BGR2Lab)
            val px = ByteArray(n * 3); lab.get(0, 0, px); lab.release()
            val ib = ByteArray(n); ink.get(0, 0, ib)
            val ch = FloatArray(n) {
                val a = (px[it * 3 + 1].toInt() and 0xff) - 128.0; val b = (px[it * 3 + 2].toInt() and 0xff) - 128.0
                sqrt(a * a + b * b).toFloat()
            }
            val hist = IntArray(512); var cnt = 0
            for (i in 0 until n) if (pure[i] && ib[i].toInt() != 0) { hist[min(511, (ch[i] * 2).toInt())]++; cnt++ }
            var cPrint = 2.0; var acc = 0
            for (b in hist.indices) { acc += hist[b]; if (acc * 2 >= cnt) { cPrint = b / 2.0; break } }
            for (i in 0 until n) if (ib[i].toInt() != 0 && ch[i] > cPrint + 16) ib[i] = 0
            for (i in 0 until n) neutral[i] = ch[i] <= cPrint + 10
            ink.put(0, 0, ib)
        }
        // text height and the pen's stroke width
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
        val k: Double
        run {
            val dt = Mat(); Imgproc.distanceTransform(ink, dt, org.opencv.geometry.Geometry.DIST_L2, 3)
            val dl = Mat(); Imgproc.dilate(dt, dl, Mat.ones(3, 3, CvType.CV_8U))
            val d = FloatArray(n); dt.get(0, 0, d); val dm = FloatArray(n); dl.get(0, 0, dm); dt.release(); dl.release()
            val r = ArrayList<Float>(); for (i in 0 until n) if (d[i] > 0f && d[i] >= dm[i]) r.add(d[i])
            r.sort(); k = if (r.isEmpty()) 3.0 else max(2.0, 2.0 * r[r.size / 2])
        }
        val font = FontProfile.of(pure, w, h)
        val lbM = Mat(); val stM = Mat(); val ceM = Mat()
        val nc = Imgproc.connectedComponentsWithStats(ink, lbM, stM, ceM, 8, CvType.CV_32S)
        val st = IntArray(nc * 5); stM.get(0, 0, st)
        val gap = (0.25 * textH).toInt() or 1
        val closeK = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(gap.toDouble(), gap.toDouble()))
        val on = 255.toByte()
        var loops = 0; var rimPx = 0; var outPx = 0
        // the printed line at a place: the tops and feet of the printed letters level with it, beside it
        fun outOfLine(x: Int, y: Int, bw: Int, bh: Int): Boolean {
            val cy = y + bh / 2.0; val cx = x + bw / 2.0
            val line = letters.filter {
                val lx = it[0] + it[2] / 2.0
                (lx < x || lx > x + bw) && abs(lx - cx) < 25 * textH && abs(it[1] + it[3] / 2.0 - cy) < 0.6 * textH && it[3] >= 0.5 * textH
            }
            if (line.size < 3) { dbg.append("outOfLine $x,$y: ${line.size} letters\n"); return false }
            val top = line.map { it[1] }.sorted()[line.size / 2]; val foot = line.map { it[1] + it[3] }.sorted()[line.size / 2]
            dbg.append("outOfLine $x,$y ${bw}x$bh: top $top foot $foot th $textH\n")
            return y < top - LINE_OUT * textH && y + bh > foot + LINE_OUT * textH
        }
        dbg.setLength(0)
        for (c in 1 until nc) {
            val x = st[c * 5]; val y = st[c * 5 + 1]; val bw = st[c * 5 + 2]; val bh = st[c * 5 + 3]
            fun why(t: String) { if (bw > 0.9 * textH && bh > 0.9 * textH && bh < 3.5 * textH) dbg.append("loop? $x,$y ${bw}x$bh: $t\n") }
            if (bh < 0.9 * textH || bh > 3.5 * textH || bw < 0.9 * textH || bw > 12 * textH) continue
            val pad = gap + 2
            val roi = Rect(max(0, x - pad), max(0, y - pad), 0, 0)
            roi.width = min(w, x + bw + pad) - roi.x; roi.height = min(h, y + bh + pad) - roi.y
            val rw = roi.width; val rh = roi.height; val rn = rw * rh
            val C = Mat(); Core.compare(lbM.submat(roi), Scalar(c.toDouble()), C, Core.CMP_EQ)   // 255 / 0
            val Cc = Mat(); Imgproc.morphologyEx(C, Cc, Imgproc.MORPH_CLOSE, closeK)
            // filled: everything the outside flood does not reach
            val ff = Cc.clone(); val fm = Mat.zeros(rh + 2, rw + 2, CvType.CV_8U)
            Imgproc.floodFill(ff, fm, Point(0.0, 0.0), Scalar(128.0))
            val cb = ByteArray(rn); C.get(0, 0, cb); val ccb = ByteArray(rn); Cc.get(0, 0, ccb); val fb = ByteArray(rn); ff.get(0, 0, fb)
            listOf(Cc, ff, fm).forEach { it.release() }
            val filled = BooleanArray(rn) { (fb[it].toInt() and 0xff) != 128 }
            val hole0 = BooleanArray(rn) { filled[it] && ccb[it].toInt() == 0 }
            // the loop's hole is the biggest one: the closing also seals small gaps between the loop and
            // letters touching it ("B.|eca"), and those letters would lie next to a hole like the rim
            val hole = if (!bigHole) hole0 else run {
                val hm = Mat(rh, rw, CvType.CV_8U); hm.put(0, 0, ByteArray(rn) { if (hole0[it]) 1 else 0 })
                val hl = Mat(); val hs = Mat(); val hc = Mat()
                val nh = Imgproc.connectedComponentsWithStats(hm, hl, hs, hc, 4, CvType.CV_32S)
                val ha = IntArray(nh * 5); hs.get(0, 0, ha); val hla = IntArray(rn); hl.get(0, 0, hla)
                listOf(hm, hl, hs, hc).forEach { it.release() }
                var best = 0; for (q in 1 until nh) if (best == 0 || ha[q * 5 + 4] > ha[best * 5 + 4]) best = q
                BooleanArray(rn) { best > 0 && hla[it] == best }
            }
            var holeN = 0; var fillN = 0; var fy0 = rh; var fy1 = -1
            for (i in 0 until rn) { if (hole[i]) holeN++; if (filled[i]) { fillN++; val yy = i / rw; fy0 = min(fy0, yy); fy1 = max(fy1, yy) } }
            if (fy1 - fy0 + 1 < 1.3 * textH || holeN < 0.25 * textH * textH || holeN < 0.05 * fillN) { why("hole ${fy1 - fy0 + 1} $holeN $fillN th $textH"); C.release(); continue }
            // distance from the outside, and from the hole
            fun dist(mask: BooleanArray): FloatArray {
                val m = Mat(rh, rw, CvType.CV_8U); m.put(0, 0, ByteArray(rn) { if (mask[it]) 1 else 0 })
                val d = Mat(); Imgproc.distanceTransform(m, d, org.opencv.geometry.Geometry.DIST_L2, 3)
                val a = FloatArray(rn); d.get(0, 0, a); m.release(); d.release(); return a
            }
            val dOut = dist(filled); val dHole = dist(BooleanArray(rn) { !hole[it] })
            val inC = BooleanArray(rn) { cb[it].toInt() != 0 }
            // the loop's own width, measured along its outer edge
            val wr: Double
            run {
                val dC = Mat(); Imgproc.distanceTransform(C, dC, org.opencv.geometry.Geometry.DIST_L2, 3)
                val dl = Mat(); Imgproc.dilate(dC, dl, Mat.ones(3, 3, CvType.CV_8U))
                val a = FloatArray(rn); dl.get(0, 0, a); dC.release(); dl.release()
                val v = ArrayList<Float>(); for (i in 0 until rn) if (inC[i] && dOut[i] <= 1.5f) v.add(2 * a[i])
                v.sort(); wr = if (v.isEmpty()) k else min(max(v[(v.size * 3) / 4].toDouble(), 1.5), 1.8 * k)   // where the pen pressed harder too
            }
            C.release()
            val rim0 = BooleanArray(rn) { inC[it] && dOut[it] <= wr + 0.5 }
            val inner = BooleanArray(rn) { inC[it] && dOut[it] > wr + 1.5 }
            val rim = BooleanArray(rn) { rim0[it] && dHole[it] <= wr + 2.5 }
            if (inner.count { it } < 0.5 * textH * k) { why("inner"); continue }
            // the loop runs round: it covers most of the outline
            var bnd = 0; var cov = 0
            for (i in 0 until rn) {
                if (!filled[i] || dOut[i] > 1.5f) continue
                bnd++
                if (!inC[i]) continue
                val xx = i % rw; val yy = i / rw; var near = false
                for (dy in -1..1) for (dx in -1..1) { val px = xx + dx; val py = yy + dy; if (px in 0 until rw && py in 0 until rh && rim0[py * rw + px]) near = true }
                if (near) cov++
            }
            if (cov < 0.6 * max(1, bnd)) { why("cov $cov/$bnd"); continue }
            // round, not a printed box: few long straight runs along the rim
            run {
                val rm = Mat(rh, rw, CvType.CV_8U); rm.put(0, 0, ByteArray(rn) { if (rim[it]) 1 else 0 })
                val L = (1.5 * textH).toInt()
                val a = Mat(); val b = Mat()
                Imgproc.morphologyEx(rm, a, Imgproc.MORPH_OPEN, Mat.ones(1, L, CvType.CV_8U))
                Imgproc.morphologyEx(rm, b, Imgproc.MORPH_OPEN, Mat.ones(L, 1, CvType.CV_8U))
                Core.bitwise_or(a, b, a)
                val straight = Core.countNonZero(a); listOf(rm, a, b).forEach { it.release() }
                if (straight > 0.3 * rim.count { it }) return@run null
                Unit
            } ?: run { why("straight"); null } ?: continue
            // what it encloses is print, a text line tall
            // (a piece the page prints the same elsewhere is print whatever the detectors called it: a circled
            // "B." the model took for pen with its loop)
            val twinIn: BooleanArray
            run {
                val im = Mat(rh, rw, CvType.CV_8U); im.put(0, 0, ByteArray(rn) { if (inner[it] && !rim[it]) 1 else 0 })
                val il = Mat(); val ist = Mat(); val ice = Mat()
                val ni = Imgproc.connectedComponentsWithStats(im, il, ist, ice, 8, CvType.CV_32S)
                val isa = IntArray(ni * 5); ist.get(0, 0, isa); val ila = IntArray(rn); il.get(0, 0, ila)
                // (only a loop round one letter — an answer's "B." — not round a word: a pen word's letters
                // inside a pen loop look like print letters loosely too)
                val one = (1 until ni).count { isa[it * 5 + 3] >= 0.6 * textH && isa[it * 5 + 4] >= 0.25 * textH * textH } == 1
                val ok = BooleanArray(ni) { q ->
                    if (q == 0 || !one || isa[q * 5 + 4] < 20) return@BooleanArray false
                    val own = Mat(); Core.compare(il.submat(Rect(isa[q * 5], isa[q * 5 + 1], isa[q * 5 + 2], isa[q * 5 + 3])), Scalar(q.toDouble()), own, Core.CMP_EQ)
                    // (the loop's inner edge may cling to it: a looser likeness, standing in the printed line)
                    val r = font.twinScore(own) >= INNER_TWIN
                    own.release(); r
                }
                listOf(im, il, ist, ice).forEach { it.release() }
                twinIn = BooleanArray(rn) { ok[ila[it]] }
            }
            var prI = 0; var hwI = 0; var iy0 = rh; var iy1 = -1
            for (i in 0 until rn) {
                if (!inner[i] || rim[i]) continue
                val p = (roi.y + i / rw) * w + roi.x + i % rw
                if (pure[p] || twinIn[i]) prI++ else if (hw[p].toInt() != 0) hwI++
                iy0 = min(iy0, i / rw); iy1 = max(iy1, i / rw)
            }
            if (prI < 30 || prI * 2 < hwI || iy1 - iy0 + 1 < 0.6 * textH) { why("inside pr $prI hw $hwI h ${iy1 - iy0 + 1}"); continue }
            // the loop is pen: the detectors already saw most of it as handwriting (a printed
            // picture's outline or a frame round printed text they see as print)
            var rimHw = 0; var rimN = 0
            for (i in 0 until rn) if (rim[i]) { rimN++; if (hw[(roi.y + i / rw) * w + roi.x + i % rw].toInt() != 0) rimHw++ }
            // ...or it stands out of the printed line it sits in, above its tops and below its feet: printed
            // letters keep to their line, a pen loop round one of them does not
            // (and runs on from strokes found as handwriting: a printed picture's outline — a snail's shell, a
            // clock's frame — stands out of the line too, with no pen in it)
            if (rimHw < 0.4 * rimN && !(rimHw >= LINE_OUT_PEN * rimN && outOfLine(roi.x, roi.y + fy0, rw, fy1 - fy0 + 1))) { why("rimHw $rimHw/$rimN"); continue }
            why("PEELED")
            // a loop found by standing out of its line (the detectors saw too little of it as pen): its rim near
            // the biggest hole is only part of it — where the gap to the letter inside is a hole of its own the
            // side there is far from it — so the rim runs on along the outer layer, unbroken, from what was found
            if (rimHw < 0.4 * rimN) {
                val q = ArrayDeque<Int>(); for (i in 0 until rn) if (rim[i]) q.add(i)
                while (q.isNotEmpty()) {
                    val i = q.removeFirst(); val xx = i % rw; val yy = i / rw
                    for (dy in -1..1) for (dx in -1..1) {
                        val px = xx + dx; val py = yy + dy
                        if (px !in 0 until rw || py !in 0 until rh) continue
                        val j = py * rw + px
                        if (rim0[j] && !rim[j]) { rim[j] = true; q.add(j) }
                    }
                }
            }
            loops++
            // inside: only pieces sitting in the printed text line are print (a pen word the loop
            // holds, or pen strokes that ran into it, are not)
            val inLine: BooleanArray
            run {
                val im = Mat(rh, rw, CvType.CV_8U); im.put(0, 0, ByteArray(rn) { if (inner[it] && !rim[it]) 1 else 0 })
                val il = Mat(); val ist = Mat(); val ice = Mat()
                val ni = Imgproc.connectedComponentsWithStats(im, il, ist, ice, 8, CvType.CV_32S)
                val isa = IntArray(ni * 5); ist.get(0, 0, isa); val ila = IntArray(rn); il.get(0, 0, ila)
                listOf(im, ist, ice).forEach { it.release() }
                val ok = BooleanArray(ni) { q ->
                    if (q == 0) return@BooleanArray false
                    val own = Mat(); org.opencv.core.Core.compare(il.submat(Rect(isa[q * 5], isa[q * 5 + 1], isa[q * 5 + 2], isa[q * 5 + 3])), Scalar(q.toDouble()), own, org.opencv.core.Core.CMP_EQ)
                    val r = font.isPrintLetter(roi.x + isa[q * 5], roi.y + isa[q * 5 + 1], isa[q * 5 + 2], isa[q * 5 + 3], own); own.release(); r
                }
                il.release()
                inLine = BooleanArray(rn) { ok[ila[it]] }
            }
            for (i in 0 until rn) {
                val p = (roi.y + i / rw) * w + roi.x + i % rw
                if (rim[i]) { hw[p] = on; pr[p] = 0; ov[p] = 0; rimPx++ }
                // (only neutral ink: a coloured loop's pale rim is pen, never print)
                else if (inner[i] && neutral[p] && (inLine[i] || twinIn[i])) { hw[p] = 0; pr[p] = on; ov[p] = 0 }
            }
            // letters touching the loop from outside ("Be|cause" against a loop round "B."): neither
            // rim nor inside, they went with the loop. With the rim (and 1 px round it) taken off, a
            // piece that is the page's printed letter, level with its text line, is print
            if (outside) run {
                val rd = Mat(rh, rw, CvType.CV_8U); rd.put(0, 0, ByteArray(rn) { if (rim[it]) 1 else 0 })
                Imgproc.dilate(rd, rd, Mat.ones(3, 3, CvType.CV_8U)); val rb = ByteArray(rn); rd.get(0, 0, rb); rd.release()
                val am = Mat(rh, rw, CvType.CV_8U); am.put(0, 0, ByteArray(rn) { if (inC[it] && !inner[it] && rb[it].toInt() == 0) 1 else 0 })
                val al = Mat(); val ast = Mat(); val ace = Mat()
                val na = Imgproc.connectedComponentsWithStats(am, al, ast, ace, 8, CvType.CV_32S)
                val asa = IntArray(na * 5); ast.get(0, 0, asa); val ala = IntArray(rn); al.get(0, 0, ala)
                listOf(am, ast, ace).forEach { it.release() }
                val ok = BooleanArray(na)
                for (q in 1 until na) {
                    val qx = asa[q * 5]; val qy = asa[q * 5 + 1]; val qw = asa[q * 5 + 2]; val qh = asa[q * 5 + 3]
                    if (asa[q * 5 + 4] < 12 || qh < 0.35 * textH || qh > 1.6 * textH || qw > 2.5 * textH) continue
                    var nn = 0; var tot = 0
                    for (yy in qy until qy + qh) for (xx in qx until qx + qw) if (ala[yy * rw + xx] == q) {
                        tot++; if (neutral[(roi.y + yy) * w + roi.x + xx]) nn++
                    }
                    if (nn * 2 < tot) continue
                    val own = Mat(); Core.compare(al.submat(Rect(qx, qy, qw, qh)), Scalar(q.toDouble()), own, Core.CMP_EQ)
                    ok[q] = font.twinScore(own) > OUTSIDE_TWIN && font.inTextLine(roi.x + qx, roi.y + qy, qw, qh, 0.45)
                    own.release()
                }
                al.release()
                for (i in 0 until rn) if (ok[ala[i]]) {
                    val p = (roi.y + i / rw) * w + roi.x + i % rw
                    if (neutral[p]) { hw[p] = 0; pr[p] = on; ov[p] = 0; outPx++ }
                }
            }
        }
        listOf(lbM, stM, ceM, ink, closeK).forEach { it.release() }
        if (loops > 0) { handwriting.put(0, 0, hw); print.put(0, 0, pr); overlap.put(0, 0, ov) }
        report = "loops: $loops peeled ($rimPx px), outside letters $outPx px\n"
    }
}
