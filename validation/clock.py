from pathlib import Path
s=Path('opt/SilencePauseController.kt').read_text()
s=s[s.index('internal class SilencePauseController'):s.index('private suspend fun decodeAudio')]
s=s[:s.index('    private fun cacheFile')]+s[s.index('    private class Timing'):]
s=s[:s.index(' = withContext(Dispatchers.IO)')]+''' {
        while (true) {
            val (list, horizon) = events.receive()
            if (horizon < 0) return list
            publish(list,horizon)
        }
    }

'''+s[s.index('    private fun prepare'):]
s=s.replace('Dispatchers.Main.immediate','Dispatchers.Unconfined').replace('android.util.Log.w("LTAutoPause", "Could not analyze lesson; playing normally", error)','throw error').replace('override fun','fun').replace('fun removeEldestEntry','override fun removeEldestEntry').replace(' : Player.Listener','')
Path('lab27/Clock.kt').write_text('''import kotlinx.coroutines.*
import java.io.File
val events=kotlinx.coroutines.channels.Channel<Pair<List<Long>,Long>>(10)
typealias Uri=String
class Context(val filesDir: File=File("."))
class MediaItem(val uri:String="3"){val localConfiguration get()=this}
class Player {data class PositionInfo(val positionMs:Long,val mediaItemIndex:Int=0)}
class ExoPlayer {
 var currentMediaItem:MediaItem?=MediaItem()
 var currentPosition=0L
 var playWhenReady=false
 val isPlaying get()=playWhenReady
 fun play(){playWhenReady=true}
 fun pause(){playWhenReady=false}
 fun prepare(){}
 fun addListener(x:Any){}
 fun removeListener(x:Any){}
}
'''+s+'''
fun main()=runBlocking {
 val p=ExoPlayer()
 val c=SilencePauseController(Context(),p,this)
 c.setEnabled(true)
 check(c.requestPlay() && !p.isPlaying)
 events.send(listOf(5521L) to 5000L)
 delay(80)
 check(p.isPlaying)
 p.currentPosition=4900L
 delay(320)
 check(!p.isPlaying)
 events.send(listOf(5521L,11500L) to 14000L)
 delay(80)
 check(p.isPlaying)
 p.currentPosition=5540L
 delay(100)
 check(!p.isPlaying)
 check(!c.requestPlay())
 p.play()
 delay(300)
 check(p.isPlaying)
 p.currentPosition=11520L
 events.send(listOf(5521L,11500L) to -1L)
 delay(100)
 check(!p.isPlaying)
 p.currentPosition=0
 c.onPositionDiscontinuity(Player.PositionInfo(11520),Player.PositionInfo(0),0)
 p.play()
 p.currentPosition=5600L
 delay(320)
 check(!p.isPlaying)
 c.close()
 println("Passed startup, guard, auto-resume, stop, Play, completion, rewind")
}
''')
