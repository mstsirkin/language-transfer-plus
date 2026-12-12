package com.doublesymmetry.trackplayer.service
import kotlinx.coroutines.*
import java.io.File
import java.nio.*

internal class LessonFFmpeg(private val job: Job, private val report: (String) -> Unit) {
    init { System.loadLibrary("ltff") }
    external fun decode(path: String): FloatArray?
    @Suppress("unused") // Called from the decoder on this job's IO thread.
    fun progress(percent: Int) {
        job.ensureActive()
        report(if (percent < 0) "Decoding with FFmpeg" else "Decoding with FFmpeg $percent%")
    }
}
fun main(args:Array<String>)=runBlocking {
 for(path in args) {
    println(path)
    val a=if(path.endsWith(".mp4")) LessonFFmpeg(Job()){}.decode(File(path).absolutePath)!! else if(path.endsWith(".s16")) old(ByteBuffer.wrap(File(path).readBytes()),44100,if(path.contains("hq")) 2 else 1,2) else {
      val b=ByteBuffer.wrap(File(path).readBytes()).order(ByteOrder.nativeOrder()).asFloatBuffer()
      FloatArray(b.remaining()).also{b.get(it)}
    }
    val r=Detectororig{}.detect(a)
    println("result $r")
 }
}
fun old(input:ByteBuffer, rate:Int, channels:Int, bytes:Int): FloatArray {
    val buffer=input.duplicate().order(ByteOrder.nativeOrder())
        val pcm = java.io.ByteArrayOutputStream()
        var nextSample = 0.0
        var sourceFrame = 0L
        var previous = 0f
                while (buffer.remaining() >= channels * bytes) {
                    var mono = 0f
                    repeat(channels) {
                        mono += if (bytes == 4) buffer.float else buffer.short / 32768f
                    }
                    mono /= channels
                    while (nextSample <= sourceFrame) {
                        val f = (nextSample - (sourceFrame-1)).coerceIn(0.0,1.0)
                        val v = if (sourceFrame == 0L) mono else (previous + (mono-previous)*f).toFloat()
                        val bits = v.toRawBits()
                        repeat(4) { pcm.write(bits ushr (8*it) and 255) }
                        nextSample += rate / 16000.0
                    }
                    previous = mono
                    sourceFrame++
                }
        val raw = pcm.toByteArray()
        val data = java.nio.ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(data.remaining()).also { data.get(it) }
}
