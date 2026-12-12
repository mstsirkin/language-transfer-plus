package com.doublesymmetry.trackplayer.service
import kotlinx.coroutines.*
import java.io.File
import java.nio.*

internal class LessonFFmpeg(private val job: Job, private val report: (String) -> Unit, private val emit: (FloatArray) -> Unit) {
    init { System.loadLibrary("ltff") }
    external fun decode(path: String): FloatArray?
    fun chunk(samples: FloatArray) { job.ensureActive(); emit(samples) }
    @Suppress("unused") // Called from the decoder on this job's IO thread.
    fun progress(percent: Int) {
        job.ensureActive()
        report(if (percent < 0) "Decoding with FFmpeg" else "Decoding with FFmpeg $percent%")
    }
}
fun main(args:Array<String>)=runBlocking {
    val stream=kotlinx.coroutines.channels.Channel<FloatArray>(Int.MAX_VALUE)
    launch(Dispatchers.IO) {
        stream.send(LessonFFmpeg(currentCoroutineContext().job,{}, { check(stream.trySend(it).isSuccess) }).decode(File(args[0]).absolutePath)!!)
        stream.close()
    }
    val r=SpeakerPauseDetector{}.detect(stream){s,h->println("$h $s")}
    println("result $r")
}
