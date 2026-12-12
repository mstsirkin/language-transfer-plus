package com.doublesymmetry.trackplayer.service

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.File
import java.nio.FloatBuffer
import java.util.PriorityQueue
import kotlin.math.*

/** Direct ONNX Runtime inference, with independent feature extraction and clustering. */
internal class Detectororig(private val report: (String) -> Unit) {
    private val fs = 16000
    private val window = 160000
    private val step = 270
    private val center = 495
    private val powers = intArrayOf(0,1,2,4,3,5,6)
    private data class Segment(val start: Int, val end: Int, val speaker: Int)
    private data class Window(val start: Int, val mask: IntArray, val nodes: IntArray)
    private data class Candidate(val stop: Int, val onset: Int)
    private data class Edge(val a: Int, val b: Int, val distance: Float)
    private val env = OrtEnvironment.getEnvironment()
    private val povey = DoubleArray(400) { (.5-.5*cos(2*PI*it/399)).pow(.85) }
    private fun mel(hz: Double) = 1127*ln(1+hz/700)
    private val filters = Array(80) { m ->
        val low = mel(20.0)+(mel(8000.0)-mel(20.0))*m/81
        val mid = mel(20.0)+(mel(8000.0)-mel(20.0))*(m+1)/81
        val high = mel(20.0)+(mel(8000.0)-mel(20.0))*(m+2)/81
        DoubleArray(257) { k -> val f=mel(k*16000.0/512); max(0.0,min((f-low)/(mid-low),(high-f)/(high-mid))) }
    }
    private val bins = filters.map { row -> row.indexOfFirst { it > 0.0 }..row.indexOfLast { it > 0.0 } }
    private fun dot(a: FloatArray,b: FloatArray): Float {
        var s=0f; for(i in a.indices) s+=a[i]*b[i]; return s
    }
    private fun normalize(a: FloatArray): FloatArray {
        val norm=sqrt(dot(a,a)).coerceAtLeast(1e-12f)
        return FloatArray(a.size) { a[it]/norm }
    }
    private fun ranges(mask: BooleanArray): List<Pair<Int,Int>> {
        val r=mutableListOf<Pair<Int,Int>>(); var i=0
        while(i<mask.size) {
            if(!mask[i]) { i++; continue }
            val start=i; while(i<mask.size && mask[i]) i++
            r.add(start to i)
        }; return r
    }
    private fun fft(re: DoubleArray, im: DoubleArray) {
        var j=0
        for(i in 1 until 512) {
            var bit=256
            while(j and bit != 0) { j=j xor bit; bit=bit shr 1 }
            j=j xor bit
            if(i<j) { val r=re[i]; re[i]=re[j]; re[j]=r; val x=im[i]; im[i]=im[j]; im[j]=x }
        }
        var len=2
        while(len<=512) {
            val theta=-2*PI/len
            val cr=cos(theta); val ci=sin(theta)
            for(i in 0 until 512 step len) {
                var wr=1.0; var wi=0.0
                for(k in i until i+len/2) {
                    val b=k+len/2; val r=re[b]*wr-im[b]*wi; val x=re[b]*wi+im[b]*wr
                    re[b]=re[k]-r; im[b]=im[k]-x; re[k]+=r; im[k]+=x
                    val nr=wr*cr-wi*ci; wi=wr*ci+wi*cr; wr=nr
                }
            }; len*=2
        }
    }
    private fun embedding(session: OrtSession, a: FloatArray): FloatArray {
        val frames=max(1,1+(a.size-400)/160)
        val features=FloatArray(frames*80); val means=DoubleArray(80)
        val re=DoubleArray(512); val im=DoubleArray(512)
        for(t in 0 until frames) {
            re.fill(0.0); im.fill(0.0)
            var mean=0.0
            for(i in 0 until 400) { re[i]=a.getOrElse(t*160+i){0f}.toDouble(); mean+=re[i] }
            mean/=400
            for(i in 0 until 400) re[i]-=mean
            for(i in 399 downTo 1) re[i]-=.97*re[i-1]
            re[0]*=.03
            for(i in 0 until 400) re[i]*=povey[i]
            fft(re,im)
            for(i in 0..256) re[i]=re[i]*re[i]+im[i]*im[i]
            for(m in 0 until 80) {
                var power=0.0
                for(k in bins[m]) power+=re[k]*filters[m][k]
                val value=ln(max(power,1.1920929e-7)).toFloat()
                features[t*80+m]=value; means[m]+=value
            }
        }
        for(t in 0 until frames) for(m in 0 until 80) features[t*80+m]-=(means[m]/frames).toFloat()
        OnnxTensor.createTensor(env,FloatBuffer.wrap(features),longArrayOf(1,frames.toLong(),80)).use { tensor ->
            session.run(mapOf("x" to tensor)).use { result ->
                val buffer=(result[0] as OnnxTensor).floatBuffer
                val values=FloatArray(buffer.remaining()); buffer.get(values); return normalize(values)
            }
        }
    }
    private fun cluster(v: List<FloatArray>): IntArray {
        val n=v.size
        if(n<2) return IntArray(n)
        val dist=Array(n){FloatArray(n)}
        val size=IntArray(n){1}; val members=Array(n){mutableListOf(it)}
        val queue=PriorityQueue<Edge>(compareBy { it.distance })
        for(i in 0 until n) for(j in i+1 until n) {
            val d=(1-dot(v[i],v[j])).coerceAtLeast(0f)
            dist[i][j]=d; dist[j][i]=d; queue.add(Edge(i,j,d))
        }
        var count=n
        while(count>2) {
            val e=queue.remove()
            val a=e.a; val b=e.b
            if(size[a]==0 || size[b]==0 || e.distance!=dist[a][b]) continue
            for(k in 0 until n) if(k!=a && k!=b && size[k]>0) {
                val d=(dist[a][k]*size[a]+dist[b][k]*size[b])/(size[a]+size[b])
                dist[a][k]=d; dist[k][a]=d; queue.add(Edge(min(a,k),max(a,k),d))
            }
            members[a].addAll(members[b]); size[a]+=size[b]; size[b]=0; count--
        }
        val labels=IntArray(n); var label=0
        for(i in 0 until n) if(size[i]>0) { for(k in members[i]) labels[k]=label; label++ }
        return labels
    }
    private fun model(name:String)=File("../speaker-models",name)
    suspend fun detect(audio: FloatArray): List<Long> {
        if(audio.isEmpty()) return emptyList()
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2); options.setInterOpNumThreads(1)
            env.createSession(model("segmentation.onnx").absolutePath,options).use { seg ->
                env.createSession(model("embedding.onnx").absolutePath,options).use { emb ->
                    return infer(seg,emb,audio)
                }
            }
        }
    }
    private suspend fun infer(seg: OrtSession,emb: OrtSession,audio: FloatArray): List<Long> {
        val startNs=System.nanoTime()
        println("SIZE "+audio.size)
        var lastAbove = -1
        for (i in audio.indices) if(abs(audio[i])>=.01f) {
            if (lastAbove>=0 && i-lastAbove>=800) println("Q ${lastAbove+1} $i")
            lastAbove=i
        }
        val windows=mutableListOf<Window>(); val vectors=mutableListOf<FloatArray>()
        val stride = window - fs // Keep one second of context across boundaries.
        val count = 1 + (max(0, audio.size - window) + stride - 1) / stride
        var start=0
        do {
            report("Analyzing speakers • ${windows.size + 1} of $count")
            currentCoroutineContext().ensureActive()
            val actual=min(window,audio.size-start)
            val x=FloatArray(window); audio.copyInto(x,0,start,start+actual)
            val mask=OnnxTensor.createTensor(env,FloatBuffer.wrap(x),longArrayOf(1,1,window.toLong())).use { t ->
                seg.run(mapOf("x" to t)).use { r ->
                    val b=(r[0] as OnnxTensor).floatBuffer
                    IntArray(b.remaining()/7) {
                        var best=0; var value=Float.NEGATIVE_INFINITY
                        for(k in 0..6) { val score=b.get(); if(score>value) { best=k;value=score } }
                        powers[best]
                    }
                }
            }
            val nodes=IntArray(3){-1}
            for(l in 0..2) {
                val exclusive=BooleanArray(mask.size){mask[it]==(1 shl l)}
                if(exclusive.count{it}*step<fs/2) continue
                val chunks=ranges(exclusive).map { (a,b) -> max(0,center+a*step-step/2) to min(actual,center+b*step-step/2) }.filter{it.second>it.first}
                val length=chunks.sumOf{it.second-it.first}
                if(length<fs/2)continue
                val speech=FloatArray(length); var off=0
                for((a,b) in chunks) { x.copyInto(speech,off,a,b); off+=b-a }
                nodes[l]=vectors.size; vectors.add(embedding(emb,speech))
            }
            println("W $start "+nodes.joinToString(" ")+" "+mask.joinToString("")+" "+(System.nanoTime()-startNs)/1000000)
            for (node in nodes) if (node>=0) println("V $node "+vectors[node].joinToString(" "))
            windows.add(Window(start,mask,nodes))
            if(start+window>=audio.size)break
            start+=stride
        } while(start<audio.size)
        if(vectors.size<2)return emptyList()
        report("Grouping speakers")
        val labels=cluster(vectors)
        val n=(audio.size+step-1)/step
        val votes=Array(2){FloatArray(n)}; val weight=FloatArray(n)
        for(w in windows) {
            for(i in w.mask.indices) {
                val frame=((w.start+i*step).toDouble()/step).roundToInt()
                if(frame>=n)continue
                val taper=0.1f+0.9f*min(1f,min(i,w.mask.lastIndex-i)/59f)
                val active=BooleanArray(2)
                for(l in 0..2) if(w.nodes[l]>=0 && w.mask[i] and (1 shl l)!=0) active[labels[w.nodes[l]]]=true
                for(k in 0..1) if(active[k]) votes[k][frame]+=taper
                weight[frame]+=taper
            }
        }
        val segments=mutableListOf<Segment>()
        for(k in 0..1) {
            val active=BooleanArray(n){weight[it]>0 && votes[k][it]/weight[it]>=.5f}
            for((a,b) in ranges(BooleanArray(n){!active[it]})) if(a>0 && b<n && (b-a)*step<.5*fs) active.fill(true,a,b)
            for((a,b) in ranges(active)) if((b-a)*step>=.3*fs) segments.add(Segment((center+a*step-step/2).coerceIn(0,audio.size),(center+b*step-step/2).coerceIn(0,audio.size),k))
        }
        segments.sortBy{it.start}
        val teacher=segments.firstOrNull()?.speaker?:return emptyList()
        println("LABELS "+labels.joinToString("") { if(it==teacher) "0" else "1" })
        val candidates=mutableListOf<Candidate>()
        for((p,c) in segments.zipWithNext()) if(p.speaker==teacher && c.speaker!=teacher && c.start>=p.end)
            candidates.add(Candidate(min(p.end+3200,(p.end+c.start)/2),c.start))
        // Very short turns may have no usable speaker embedding. Only infer
        // a student after an identified teacher and a measured half-second gap.
        // Never override a recognized speaker in an overlapping window.
        val unknown = BooleanArray(n)
        for (w in windows) {
            for ((i, mask) in w.mask.withIndex()) {
                val slot = when (mask) { 1 -> 0; 2 -> 1; 4 -> 2; else -> continue }
                if (w.nodes[slot] >= 0) continue
                val frame = ((w.start+i*step).toDouble()/step).roundToInt()
                if (frame < n && votes[0][frame] == 0f && votes[1][frame] == 0f)
                    unknown[frame] = true
            }
        }
        for ((a,b) in ranges(unknown)) {
            if ((b-a)*step < fs*12/100) continue // ignore isolated segmentation noise
            val onset = center+a*step-step/2
            val prior = segments.lastOrNull { it.start < onset } ?: continue
            if (prior.speaker != teacher || prior.end >= onset || onset >= audio.size) continue
            if (candidates.any { abs(it.onset-onset) < fs/4 }) continue
            val stop = min(prior.end+3200, (prior.end+onset)/2)
            var lo = stop
            var hi = stop
            while (lo > max(0, prior.end-fs/10) && abs(audio[lo-1]) < .01f) lo--
            while (hi < min(audio.size, onset+fs/10) && abs(audio[hi]) < .01f) hi++
            if (hi-lo >= fs/2 && min(stop-lo, hi-stop) >= fs/20 && hi >= onset-fs/10)
                candidates.add(Candidate(stop, onset))
        }
        println("BASIC "+candidates.joinToString(" "){it.stop.toString()})
        val profiles=Array(2){mutableListOf<FloatArray>()}
        for((index,s) in segments.withIndex()) {
            report("Building voice profiles • ${index+1} of ${segments.size}")
            currentCoroutineContext().ensureActive()
            if(s.end-s.start>=12800) profiles[s.speaker].add(embedding(emb,audio.copyOfRange(s.start,min(s.end,s.start+64000))))
        }
        if(profiles.all{it.isNotEmpty()}) {
            val centroids=profiles.map { vs -> normalize(FloatArray(vs[0].size){d -> vs.sumOf{it[d].toDouble()}.toFloat()/vs.size}) }
            fun score(a:Int,b:Int):Float? {
                if(b-a<4000)return null
                val v=embedding(emb,audio.copyOfRange(a,b))
                println("EM $a $b "+v.joinToString(" "))
                return dot(v,centroids[teacher])-dot(v,centroids[1-teacher])
            }
            val gaps=mutableListOf<Pair<Int,Int>>()
            var prev=-1
            for(i in audio.indices) if(abs(audio[i])>=.01f) {
                if(prev>=0 && i-prev>=2400)gaps.add(prev+1 to i)
                prev=i
            }
            for((i,g) in gaps.withIndex()) {
                report("Finding answers • ${i+1} of ${gaps.size}")
                currentCoroutineContext().ensureActive()
                val (a,b)=g
                if(b-a<12000)continue
                val lo=max(if(i==0)0 else gaps[i-1].second,a-32000)
                val hi=min(if(i==gaps.lastIndex)audio.size else gaps[i+1].first,b+32000)
                val before=score(lo,a)?:continue; val after=score(b,hi)?:continue
                if(before>=.05f && after<=-.05f && candidates.none{abs(it.onset-b)<4000})candidates.add(Candidate(a+3200,b))
            }
        }
        return candidates.map{it.stop*1000L/fs}.distinct().sorted()
    }
}
