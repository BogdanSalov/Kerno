package ua.kerno.app

import android.Manifest
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognitionSupport
import android.speech.RecognitionSupportCallback
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer

/**
 * Диктування. Мову розпізнає сам телефон, якщо вміє. Інакше звук пішов би на чужі сервери,
 * тож на це треба окрема згода: решта Kerno працює лише з комп'ютером користувача.
 */
class Dictation(private val activity: MainActivity, private val listener: Listener) {
    interface Listener {
        /** Почуте від початку фрази; `final` — фраза завершена, далі буде нова. */
        fun heard(text: String, final: Boolean)
        fun dictationChanged()
    }

    private val main = Handler(Looper.getMainLooper())
    private var recognizer: SpeechRecognizer? = null
    private var stopping = false
    private var partial = ""

    /** Чи мікрофон увімкнено. */
    var active = false
        private set

    /** Чи йде звук на сервери служби розпізнавання. */
    var online = false
        private set

    fun toggle() {
        if (active) stop() else if (recognizer == null) activity.withPermission(
            Manifest.permission.RECORD_AUDIO,
            no = { activity.toast("Щоб диктувати, дозвольте Kerno мікрофон у налаштуваннях телефона") },
            yes = ::prepare,
        )
    }

    /** Договорити: останні слова ще прийдуть. */
    private fun stop() {
        val current = recognizer
        if (stopping || current == null) return cancel()
        stopping = true
        current.stopListening()
        main.postDelayed({ if (recognizer === current) cancel() }, 3_000)
    }

    /** Вимкнути відразу; уже показаний текст лишається. */
    fun cancel() {
        val current = recognizer ?: return
        recognizer = null
        active = false
        current.destroy()
        listener.dictationChanged()
    }

    private fun intent() = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
        .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
        .putExtra(RecognizerIntent.EXTRA_LANGUAGE, LANGUAGE)
        .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)

    private fun prepare() {
        if (recognizer != null) return
        if (Build.VERSION.SDK_INT < 31 || !SpeechRecognizer.isOnDeviceRecognitionAvailable(activity)) return askOnline()
        val local = SpeechRecognizer.createOnDeviceSpeechRecognizer(activity)
        recognizer = local
        if (Build.VERSION.SDK_INT < 33) return listen(local, false)
        // Не всі служби відповідають, чи знають мову. Тоді це покаже сама спроба.
        val silent = Runnable { if (recognizer === local) listen(local, false) }
        main.postDelayed(silent, 2_000)
        local.checkRecognitionSupport(intent(), activity.mainExecutor, object : RecognitionSupportCallback {
            override fun onSupportResult(support: RecognitionSupport) {
                if (recognizer !== local || active) return
                main.removeCallbacks(silent)
                when {
                    knows(support.installedOnDeviceLanguages) -> listen(local, false)
                    !activity.hub.speechOnline && knows(support.supportedOnDeviceLanguages + support.pendingOnDeviceLanguages) -> {
                        cancel()
                        askDownload()
                    }
                    else -> {
                        cancel()
                        askOnline()
                    }
                }
            }

            override fun onError(error: Int) {
                if (recognizer !== local || active) return
                main.removeCallbacks(silent)
                listen(local, false)
            }
        })
    }

    private fun askDownload() {
        if (Build.VERSION.SDK_INT < 33) return
        val text = "Телефон може розпізнавати українську сам, але спершу має завантажити мовний пакет. Після цього звук не залишатиме телефона."
        activity.dialog("Завантажити українську?", activity.label(text, 15, R.color.muted), "Завантажити", "Через інтернет" to ::askOnline) {
            val local = SpeechRecognizer.createOnDeviceSpeechRecognizer(activity)
            local.triggerModelDownload(intent())
            // Запит має дійти до служби, перш ніж від неї від'єднатися.
            main.postDelayed(local::destroy, 10_000)
            activity.toast("Телефон завантажує мову. Спробуйте диктувати за кілька хвилин")
        }
    }

    private fun askOnline() {
        if (activity.isFinishing) return
        if (!SpeechRecognizer.isRecognitionAvailable(activity)) {
            activity.toast("На телефоні немає служби розпізнавання мови")
            return
        }
        if (activity.hub.speechOnline) return listenOnline()
        val text = "Kerno не знайшов на телефоні розпізнавання української без інтернету.\n\n" +
            "Якщо дозволити, звук із мікрофона отримає служба розпізнавання мови телефона, зазвичай від Google, і може надіслати його на свої сервери. " +
            "Решти чату ця служба не бачить.\n\nДозвіл можна забрати в меню чату."
        activity.dialog("Надсилати звук в інтернет?", activity.label(text, 15, R.color.muted), "Дозволити") {
            activity.hub.speechOnline = true
            listenOnline()
        }
    }

    private fun listenOnline() {
        if (recognizer != null) return
        listen(SpeechRecognizer.createSpeechRecognizer(activity).also { recognizer = it }, true)
    }

    private fun listen(current: SpeechRecognizer, online: Boolean) {
        this.online = online
        active = true
        stopping = false
        partial = ""
        current.setRecognitionListener(Events(current))
        current.startListening(intent())
        listener.dictationChanged()
    }

    private inner class Events(private val current: SpeechRecognizer) : RecognitionListener {
        private fun text(results: Bundle?) =
            results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.trim().orEmpty()

        /** Завершує фразу; false, якщо її не було. */
        private fun finish(text: String): Boolean {
            val phrase = text.ifEmpty { partial }
            partial = ""
            if (phrase.isNotEmpty()) listener.heard(phrase, true)
            return phrase.isNotEmpty()
        }

        override fun onPartialResults(results: Bundle?) {
            if (recognizer !== current) return
            partial = text(results).ifEmpty { return }
            listener.heard(partial, false)
        }

        override fun onResults(results: Bundle?) {
            if (recognizer !== current) return
            // Служба завершує фразу на кожній паузі, а довгий запит диктують із паузами.
            if (finish(text(results)) && !stopping) main.post {
                when {
                    recognizer !== current -> {}
                    stopping -> cancel()
                    else -> current.startListening(intent())
                }
            } else cancel()
        }

        override fun onError(error: Int) {
            if (recognizer !== current) return
            val spoke = finish("")
            val wasOnline = online
            val stopped = stopping
            cancel()
            when (error) {
                // Тиша: людина договорила.
                SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> {}
                SpeechRecognizer.ERROR_AUDIO, SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> activity.toast("Мікрофон недоступний")
                SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> activity.toast("Розпізнавання мови зайняте. Спробуйте ще раз")
                SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> activity.toast("Для розпізнавання мови немає інтернету")
                else -> when {
                    stopped || spoke -> {}
                    wasOnline -> activity.toast("Не вдалося розпізнати мову (помилка $error)")
                    else -> askOnline()
                }
            }
        }

        override fun onReadyForSpeech(params: Bundle?) {}
        override fun onBeginningOfSpeech() {}
        override fun onRmsChanged(rmsdB: Float) {}
        override fun onBufferReceived(buffer: ByteArray?) {}
        override fun onEndOfSpeech() {}
        override fun onEvent(type: Int, params: Bundle?) {}
    }

    companion object {
        private const val LANGUAGE = "uk-UA"

        fun knows(languages: List<String>) = languages.any { it.replace('_', '-').substringBefore('-').equals("uk", true) }
    }
}

/** Вставляє почуте між текстом до і після курсора; повертає обидві частини нового тексту. */
fun joinSpoken(before: String, spoken: String, after: String): Pair<String, String> {
    val last = before.trimEnd(' ').lastOrNull()
    val phrase = if (last == null || last in ".!?…\n") spoken.replaceFirstChar(Char::uppercaseChar) else spoken
    val space = before.isNotEmpty() && !before.last().isWhitespace() && before.last() !in "([«\""
    val gap = after.firstOrNull()?.isLetterOrDigit() == true
    return (before + (if (space) " " else "") + phrase) to ((if (gap) " " else "") + after)
}
