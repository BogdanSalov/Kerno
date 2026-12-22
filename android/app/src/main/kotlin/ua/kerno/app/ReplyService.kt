package ua.kerno.app

import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.util.Log

/**
 * Не дає системі приспати згорнутий додаток, поки він чекає на відповідь: інакше сповіщення прийшло б
 * лише після повернення. Сам нічого не завантажує, запити веде [Hub].
 */
class ReplyService : Service() {
    private val hub get() = (application as App).hub
    private val handler = Handler(Looper.getMainLooper())
    private var lock: PowerManager.WakeLock? = null
    private val check = object : Runnable {
        override fun run() {
            if (hub.lostInBackground()) giveUp() else handler.postDelayed(this, CHECK)
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        running = this
        update()
        return START_NOT_STICKY
    }

    private fun update() {
        val chats = hub.busyChats()
        if (chats.isEmpty()) return finish()
        try {
            val notification = hub.notices.working(chats)
            if (Build.VERSION.SDK_INT >= 29) startForeground(ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
            else startForeground(ID, notification)
        } catch (e: IllegalStateException) {
            // Додаток згорнули раніше, ніж служба запустилася: система вже не дозволяє.
            Log.w("Kerno", "ReplyService", e)
            return finish()
        }
        if (lock == null) {
            lock = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "kerno:reply")
                .also { it.acquire(MAX_WAKE) }
            handler.postDelayed(check, CHECK)
        }
    }

    private fun giveUp() {
        hub.busyChats().forEach { hub.notices.show(it, LOST) }
        finish()
    }

    private fun finish() {
        // Запит, який почнеться до onDestroy, має запустити службу знову, а не оновити цю.
        if (running === this) running = null
        stopSelf()
    }

    /** Android 15+ дає таким службам 6 годин на добу. */
    override fun onTimeout(startId: Int, fgsType: Int) = giveUp()

    override fun onDestroy() {
        if (running === this) running = null
        handler.removeCallbacks(check)
        lock?.takeIf { it.isHeld }?.release()
        super.onDestroy()
    }

    companion object {
        private const val ID = 1
        private const val CHECK = 60_000L
        private const val MAX_WAKE = 6 * 60 * 60 * 1000L
        private val LOST = Notice("Kerno більше не стежить за відповіддю", "Відкрийте чат, щоб забрати її з комп'ютера")
        private var running: ReplyService? = null

        /** Запускає, оновлює або зупиняє службу відповідно до запитів у [Hub]. */
        fun sync(context: Context, hub: Hub) {
            running?.let { return it.update() }
            if (hub.busyChats().isEmpty() || !hub.notices.allowed) return
            // Не startForegroundService: коротка відповідь може завершитися, перш ніж служба стане видимою, і система закрила б додаток.
            try {
                context.startService(Intent(context, ReplyService::class.java))
            } catch (e: IllegalStateException) {
                Log.w("Kerno", "ReplyService", e)
            }
        }
    }
}
