package ua.kerno.app

import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast

const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT

fun Context.dp(value: Int): Int = Math.round(value * resources.displayMetrics.density)

fun Context.toast(text: String) = Toast.makeText(this, text, Toast.LENGTH_LONG).show()

fun Context.copy(text: String) {
    getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("Kerno", text))
    // З Android 13 система сама показує, що скопійовано.
    if (android.os.Build.VERSION.SDK_INT < 33) toast("Скопійовано")
}

fun Context.shape(fill: Int, radius: Int, stroke: Int? = null): GradientDrawable = GradientDrawable().apply {
    setColor(getColor(fill))
    cornerRadius = dp(radius).toFloat()
    stroke?.let { setStroke(dp(1), getColor(it)) }
}

fun Context.pressable(fill: Drawable, radius: Int): Drawable =
    RippleDrawable(ColorStateList.valueOf(getColor(R.color.muted) and 0x00FFFFFF or 0x40000000), fill, shape(R.color.text, radius))

fun Context.column(build: LinearLayout.() -> Unit = {}) = LinearLayout(this).apply {
    orientation = LinearLayout.VERTICAL
    build()
}

fun Context.row(build: LinearLayout.() -> Unit = {}) = LinearLayout(this).apply {
    orientation = LinearLayout.HORIZONTAL
    gravity = Gravity.CENTER_VERTICAL
    build()
}

fun Context.label(text: CharSequence, size: Int = 16, color: Int = R.color.text, bold: Boolean = false, mono: Boolean = false) =
    TextView(this).apply {
        this.text = text
        textSize = size.toFloat()
        setTextColor(getColor(color))
        typeface = Typeface.create(if (mono) Typeface.MONOSPACE else Typeface.DEFAULT, if (bold) Typeface.BOLD else Typeface.NORMAL)
        setLineSpacing(0f, 1.15f)
    }

fun Context.heading(text: String) = label(text, 18, bold = true).apply {
    if (android.os.Build.VERSION.SDK_INT >= 28) isAccessibilityHeading = true
}

fun Context.button(text: String, primary: Boolean = false, click: (View) -> Unit) =
    label(text, 15, if (primary) R.color.on_accent else R.color.text, bold = true).apply {
        gravity = Gravity.CENTER
        minHeight = dp(48)
        setPadding(dp(18), dp(8), dp(18), dp(8))
        background = pressable(if (primary) shape(R.color.accent, 12) else shape(R.color.surface, 12, R.color.line), 12)
        setOnClickListener(click)
        asButton()
    }

fun Context.iconButton(icon: Int, description: String, color: Int = R.color.text, fill: Int? = null, click: (View) -> Unit) =
    ImageButton(this).apply {
        setImageResource(icon)
        imageTintList = ColorStateList.valueOf(getColor(color))
        contentDescription = description
        tooltipText = description
        minimumWidth = dp(48)
        minimumHeight = dp(48)
        background = pressable(shape(fill ?: R.color.bg, 24), 24)
        setOnClickListener(click)
    }

fun Context.field(hint: String, value: String = "") = EditText(this).apply {
    this.hint = hint
    setText(value)
    textSize = 16f
    setTextColor(getColor(R.color.text))
    setHintTextColor(getColor(R.color.muted))
    background = shape(R.color.surface, 12, R.color.line)
    setPadding(dp(14), dp(12), dp(14), dp(12))
    minHeight = dp(48)
}

fun View.asButton() {
    accessibilityDelegate = object : View.AccessibilityDelegate() {
        override fun onInitializeAccessibilityNodeInfo(host: View, info: AccessibilityNodeInfo) {
            super.onInitializeAccessibilityNodeInfo(host, info)
            info.className = "android.widget.Button"
        }
    }
}

fun LinearLayout.put(view: View, width: Int = MATCH, height: Int = WRAP, top: Int = 0, start: Int = 0, weight: Float = 0f): View {
    addView(view, LinearLayout.LayoutParams(width, height, weight).apply {
        topMargin = context.dp(top)
        marginStart = context.dp(start)
    })
    return view
}

/** Смуга з назвою екрана. */
fun Context.topBar(title: View, back: (() -> Unit)?, vararg actions: View) = row {
    setPadding(dp(if (back == null) 20 else 4), dp(4), dp(4), dp(4))
    minimumHeight = dp(56)
    back?.let { put(iconButton(R.drawable.ic_back, "Назад") { _ -> it() }, dp(48), dp(48)) }
    put(title, 0, weight = 1f, start = if (back == null) 0 else 4)
    actions.forEach { put(it, dp(48), dp(48)) }
}

fun Context.dialog(title: String, content: View?, ok: String, other: Pair<String, () -> Unit>? = null, action: () -> Unit): AlertDialog {
    val box = content?.let { view ->
        FrameLayout(this).apply {
            setPadding(dp(24), dp(12), dp(24), 0)
            addView(view)
        }
    }
    return AlertDialog.Builder(this).setTitle(title).setView(box)
        .setPositiveButton(ok) { _, _ -> action() }
        .apply { other?.let { (name, act) -> setNeutralButton(name) { _, _ -> act() } } }
        .setNegativeButton("Скасувати", null)
        .show()
}

fun Context.choose(title: String, options: List<Pair<String, String>>, selected: String, pick: (String) -> Unit) {
    AlertDialog.Builder(this).setTitle(title)
        .setSingleChoiceItems(options.map { it.second }.toTypedArray(), options.indexOfFirst { it.first == selected }) { d, i ->
            d.dismiss()
            pick(options[i].first)
        }
        .setNegativeButton("Скасувати", null)
        .show()
}
