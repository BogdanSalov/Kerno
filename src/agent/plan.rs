//! План великого завдання. Модель першим кроком ділить завдання на кілька малих, а сервер
//! дає їх по одному: мала модель краще тримає одну коротку мету, ніж увесь запит одразу.

use serde_json::Value;

/// Псевдоінструменти циклу: у списку кроків їх видно, але через `run_tool` модель їх не викличе.
pub(super) const TOOL: &str = "plan";
pub(super) const STEP: &str = "plan_step";

const MAX_STEPS: usize = 6;
const MARK: &str = "Plan step ";

pub(super) const INSTRUCTIONS: &str = "\nThe task is large. Your first reply must be a plan of 2-6 small steps in the order of work, each doable with a few tool calls:\n\
    {\"thought\": \"split the task\", \"tool\": \"plan\", \"args\": {\"steps\": [\"first step\", \"second step\"]}}\n\
    You will then receive the steps one at a time.\n";

/// Чи варто витрачати виклик моделі на план. Коротке завдання з однією дією йде без нього.
pub(crate) fn needed(task: &str) -> bool {
    const SEQUENCE: &[&str] = &[
        "потім", "після цього", "а також", "крім того", "наприкінці", "спершу", "спочатку",
        " then ", "after that", " also ", "finally",
    ];
    const LARGE: &[&str] = &[
        "з нуля", "рефактор", "перепиши", "мігр", "застосун", "додаток", "весь проєкт", "увесь проєкт", "весь проект",
        "у всіх файлах", "refactor", "rewrite", "migrate", "from scratch", "application",
    ];
    let mut prose = String::new();
    let (mut items, mut fenced) = (0, false);
    for line in task.lines() {
        let line = line.trim();
        if line.starts_with("```") {
            fenced = !fenced;
        } else if !fenced {
            let rest = line.trim_start_matches(|c: char| c.is_ascii_digit());
            let numbered = rest.len() < line.len() && rest.starts_with(['.', ')']);
            items += usize::from(numbered || line.starts_with("- ") || line.starts_with("* ") || line.starts_with('•'));
            prose.push_str(&line.to_lowercase());
            prose.push(' ');
        }
    }
    if ["склади план", "за планом", "make a plan"].iter().any(|w| prose.contains(w)) {
        return true;
    }
    let count = |words: &[&str]| words.iter().filter(|w| prose.contains(**w)).count();
    let words = prose.split_whitespace().count();
    let score = usize::from(words >= 30)
        + usize::from(words >= 70)
        + if items >= 2 { 2 } else { 0 }
        + count(SEQUENCE).min(2)
        + count(LARGE).min(1);
    score >= 2
}

/// Кроки з аргументів `plan`. Зайві понад ліміт зливаються з останнім, щоб нічого не загубити.
pub(super) fn parse(args: &Value) -> Vec<String> {
    let mut steps: Vec<String> = args["steps"].as_array().into_iter().flatten()
        .filter_map(Value::as_str)
        .map(|s| super::tools::clip(s.trim(), 300))
        .filter(|s| !s.is_empty())
        .collect();
    if steps.len() > MAX_STEPS {
        let tail = steps.split_off(MAX_STEPS - 1).join("; ");
        steps.push(tail);
    }
    steps
}

pub(super) fn listing(steps: &[String]) -> String {
    steps.iter().enumerate().map(|(i, s)| format!("{}. {s}", i + 1)).collect::<Vec<_>>().join("\n")
}

/// Повідомлення, з яким модель починає крок `done + 1`.
pub(super) fn instruction(steps: &[String], done: usize) -> String {
    let ending = if done + 1 == steps.len() {
        "This is the last step. Once it is done, \"answer\" is the final reply to the user about the whole task, in the user's language."
    } else {
        "Do only this step now. Once it is done, reply with \"answer\": one or two sentences on what was done and which files matter. If it is already done, answer at once."
    };
    format!("{MARK}{} of {}: {}\n{ending}", done + 1, steps.len(), steps[done])
}

/// Коли бракує контексту: прибирає хід найстарішого завершеного кроку, лишаючи його мету й підсумок.
pub(super) fn drop_finished_step(messages: &mut Vec<(String, String)>) -> bool {
    let marks: Vec<usize> = messages.iter().enumerate()
        .filter(|(_, (role, text))| role == "user" && text.starts_with(MARK))
        .map(|(i, _)| i)
        .collect();
    for pair in marks.windows(2) {
        // Останнє повідомлення перед наступним кроком — підсумок.
        if pair[1] - pair[0] > 2 {
            messages.drain(pair[0] + 1..pair[1] - 1);
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_large_tasks_get_a_plan() {
        for small in [
            "Скільки буде 17*23+4?",
            "Поясни, чому падає test_add",
            "Виправ реалізацію add, через яку падає test_math_ops.py. Збережи виправлення. Тест залиш без змін.",
            "Нагадай завтра о 9:00 оплатити рахунок, а також купити хліб",
            "Що тут не так?\n```\n1. a\n2. b\n3. c\n```",
        ] {
            assert!(!needed(small), "{small}");
        }
        for large in [
            "Зроби:\n1. форму входу\n2. перевірку пароля\n3. тести",
            "Спершу додай модуль config, потім перенеси туди всі налаштування",
            "Напиши з нуля застосунок для нотаток, а також тести до нього",
            "Склади план і додай експорт",
        ] {
            assert!(needed(large), "{large}");
        }
    }

    #[test]
    fn long_plans_are_merged_without_losing_steps() {
        let steps = parse(&json!({"steps": ["a", " ", "b", "c", "d", "e", "f", "g", 5]}));
        assert_eq!(steps, ["a", "b", "c", "d", "e", "f; g"]);
        assert!(parse(&json!({"steps": "a"})).is_empty());
    }

    #[test]
    fn finished_steps_shrink_to_their_summary() {
        let steps = vec!["one".to_string(), "two".into()];
        let user = |t: String| ("user".to_string(), t);
        let bot = |t: &str| ("assistant".to_string(), t.to_string());
        let mut messages = vec![
            user("task".into()), bot("plan"),
            user(instruction(&steps, 0)), bot("call"), user("Observation (x):\nlong".into()), bot("summary"),
            user(instruction(&steps, 1)), bot("call 2"), user("Observation (y):\nkeep".into()),
        ];
        assert!(drop_finished_step(&mut messages));
        let texts: Vec<_> = messages.iter().map(|(_, t)| t.lines().next().unwrap()).collect();
        assert_eq!(texts, ["task", "plan", "Plan step 1 of 2: one", "summary", "Plan step 2 of 2: two", "call 2", "Observation (y):"]);
        assert!(!drop_finished_step(&mut messages));
    }
}
