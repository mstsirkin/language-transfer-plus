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
        fun score(a:Int,b:Int):Float? {
            if(b-a<4000)return null
            val v=embedding(emb,audio.copyOfRange(a,b))
            println("EM $a $b "+v.joinToString(" "))
            return 0f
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
            }
        return emptyList()
    }
}
