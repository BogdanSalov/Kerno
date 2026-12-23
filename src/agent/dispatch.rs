//! Диспетчер: вирішує, чи відповісти на повідомлення в чаті, чи віддати його агенту, і якому
//! внутрішньому помічнику. Працює за правилами, без виклику моделі.
//!
//! Помилка в бік чату дешева: людина уточнить. Помилка в бік вузького помічника теж не
//! безвихідна, бо він може попросити решту інструментів ([`super::MORE_TOOLS`]). Тому змішані
//! завдання отримує загальний агент з усіма інструментами.

use super::{docs, quick, AgentProfile};
use crate::router::{route_role, Role};

/// Що диспетчер знає про чат, крім самого повідомлення.
#[derive(Default)]
pub struct Situation {
    /// Є готова модель, яка вміє викликати інструменти.
    pub agent: bool,
    pub web: bool,
    pub workspace: bool,
    /// Назви документів чату.
    pub documents: Vec<String>,
    /// Хто виконував попереднє повідомлення, якщо це був агент.
    pub previous: Option<AgentProfile>,
    /// Статті з останнього пошуку: «прочитай статтю 2».
    pub papers: Vec<crate::papers::Paper>,
}

struct Text {
    /// Повідомлення малими літерами без блоків коду, з одним пробілом між словами.
    prose: String,
    words: Vec<String>,
}

impl Text {
    fn new(task: &str) -> Self {
        let mut fenced = false;
        let mut words = Vec::new();
        for line in task.lines() {
            if line.trim_start().starts_with("```") {
                fenced = !fenced;
            } else if !fenced {
                words.extend(line.split_whitespace().map(super::when::normalize).filter(|w| !w.is_empty()));
            }
        }
        Text { prose: format!(" {} ", words.join(" ")), words }
    }

    /// Є слово з таким початком. Початок із пробілом усередині шукається як фраза.
    fn has(&self, starts: &[&str]) -> bool {
        starts.iter().any(|s| if s.contains(' ') { self.prose.contains(&format!(" {s}")) } else { self.words.iter().any(|w| w.starts_with(s)) })
    }

    fn starts(&self, options: &[&str]) -> bool {
        options.iter().any(|o| self.prose[1..].starts_with(&format!("{o} ")))
    }
}

const EDITS: &[&str] = &[
    "виправ", "полагодь", "додай", "зміни", "змінити", "онови", "створи", "перепиши", "видали", "реаліз", "напиши", "зроби", "перейменуй",
    "fix", "add", "change", "update", "create", "write", "implement", "rename", "remove",
];

/// Помічник для повідомлення або None, якщо вистачить звичайної відповіді.
pub fn choose(task: &str, at: &Situation) -> Option<AgentProfile> {
    // Ці прохання виконує сервер, модель для них не потрібна.
    if quick::parse(task, chrono::Local::now()).is_some() {
        return Some(AgentProfile::Organizer);
    }
    if at.workspace && super::workspace_tasks::direct(task).map_or(true, |d| d.is_some()) {
        return Some(AgentProfile::General);
    }
    if !at.agent {
        return None;
    }
    if super::save::target(task).is_some() {
        return Some(AgentProfile::General);
    }
    let text = Text::new(task);
    let mut found = Vec::new();
    if organizing(&text) {
        found.push(AgentProfile::Organizer);
    }
    if reading(&text, task, at) {
        found.push(AgentProfile::Documents);
    }
    let scholarly = at.web && scientific(&text, task, at);
    if scholarly {
        // Статтю з переліку сервер сам завантажить і прочитає, тож помічник для документів тут зайвий.
        found.retain(|f| *f != AgentProfile::Documents);
        found.push(AgentProfile::Papers);
    }
    if at.web && !scholarly && researching(&text) {
        found.push(AgentProfile::Research);
    }
    if at.workspace && !scholarly {
        found.extend(coding(&text, task));
    }
    if text.words.iter().any(|w| w == "файл" || w == "file") && text.has(&["збережи", "запиши", "створи", "save", "write", "create"]) {
        found.push(AgentProfile::General);
    }
    match found[..] {
        [one] => Some(one),
        [] if text.starts(&["агент", "агенте"]) => Some(AgentProfile::General),
        [] => at.previous.filter(|_| continues(&text)),
        _ => Some(AgentProfile::General),
    }
}

fn organizing(text: &Text) -> bool {
    text.has(&[
        "нагадуван", "мої задачі", "моїх задач", "мої справи", "список задач", "списку задач", "список справ", "списку справ", "додай задач",
        "додай у задачі", "додай в задачі", "додай справ", "закрий задач", "видали задач", "познач задач", "перенеси задач", "розплануй", "сплануй",
        "план на день", "план на тиждень", "план на завтра", "план на сьогодні", "дедлайн", "to-do", "todo", "my tasks", "remind me", "reminder",
    ]) || (text.has(&["нагадай"]) && super::when::UNCLEAR.iter().chain(&["завтра", "сьогодні", "післязавтра", "через", "о"]).any(|w| text.words.iter().any(|x| x == w)))
}

fn reading(text: &Text, task: &str, at: &Situation) -> bool {
    if at.documents.is_empty() {
        return false;
    }
    let office = |name: &str| {
        // README й нотатки в коді — справа помічників для коду, доки їх не назвали документом.
        !at.workspace || ![".md", ".txt", ".html", ".htm"].iter().any(|e| name.to_lowercase().ends_with(e))
    };
    let kind = text.has(&["документ", "договор", "договір", "pdf", "excel", "ексель", "екселі", "таблиц", "презентац", "csv", "xlsx", "docx", "spreadsheet"]);
    // «Документація» починається так само, як «документ», але це про код.
    let documentation = text.has(&["документац"]) && !text.words.iter().any(|w| w.starts_with("документ") && !w.starts_with("документац"));
    if kind && !documentation && at.documents.iter().any(|d| office(d)) {
        return true;
    }
    // «Порівняй мої статті», «зроби конспект статті» — про додані PDF.
    if text.has(&["статт", "статей", "статях", "конспект", "публікац"]) && !text.starts(&["напиши", "склади", "придумай"]) && !text.has(&["в інтернеті", "у інтернеті", "в мережі"])
        && at.documents.iter().any(|d| d.to_lowercase().ends_with(".pdf")) {
        return true;
    }
    if text.has(&["файл", "файлі", "у файлах"]) && !at.workspace {
        return true;
    }
    docs::mentioned(&at.documents, task).iter().any(|d| office(d))
}

/// Пошук наукових статей або читання тієї, на яку послалися номером, DOI чи посиланням на PDF.
fn scientific(text: &Text, task: &str, at: &Situation) -> bool {
    if !crate::papers::references(task, &at.papers).is_empty() {
        return !text.starts(&["напиши", "склади"]);
    }
    if text.has(&["arxiv", "pubmed", "semantic scholar", "openalex", "google scholar", "scientific papers", "research papers", "find papers", "peer-reviewed"]) {
        return true;
    }
    if text.has(&["новин", "газет", "блог", "на хабр", "вікіпед"]) || text.starts(&["напиши", "склади", "придумай", "переклади", "виправ"]) {
        return false;
    }
    let asks = text.has(&["знайди", "пошукай", "шукай", "підбери", "що каж", "що пишуть", "які", "чи є", "є", "огляд", "порадь", "покажи"]);
    asks && (text.has(&[
        "наукові статт", "наукових стат", "наукову статт", "наукові робот", "наукових робіт", "наукові публікац", "наукових публікац", "наукові дослідж", "наукових дослідж",
        "наукові джерел", "наукових джерел", "наукову літератур", "наукової літератур", "дослідження про", "дослідження щодо", "дослідження на тему", "публікації про",
        "публікації на тему", "каже наука", "кажуть дослідж", "метааналіз", "мета-аналіз", "клінічні дослідж", "клінічних дослідж",
    ]) || (!text.has(&["в інтернеті", "у інтернеті", "в мережі"]) && text.has(&["статті про", "статті щодо", "статті на тему", "статті з", "статей про", "статей на тему", "статтю про"])))
}

fn researching(text: &Text) -> bool {
    text.has(&[
        "пошукай", "загугли", "погугли", "в інтернеті", "у інтернеті", "в мережі", "знайди інформаці", "знайди джерел", "знайди статт", "збери інформаці",
        "з джерелами", "досліди", "зроби огляд ринку", "порівняй ціни", "search the web", "look up", "find sources", "research",
    ])
}

fn coding(text: &Text, task: &str) -> Option<AgentProfile> {
    let project = text.has(&["проєкт", "проект", "репозитор", "код", "коді", "readme", "workspace", "project", "repo", "codebase", "рев'ю", "ревю"]) && !text.has(&["кодекс"]);
    let concept = text.starts(&["що таке", "яка різниця", "чим відрізняється", "what is", "what are"]);
    if !project && (concept || route_role(task, false, false) != Role::Code) {
        return None;
    }
    let edits = text.has(EDITS);
    let tests = text.has(&["тест", "test", "ci", "збірк", "build"]);
    let failing = text.has(&["пада", "впа", "fail", "помилк", "не проход", "не збира", "не компіл", "error"]);
    let mut kinds = Vec::new();
    let review = text.has(&["рев'ю", "ревю", "review", "diff"]);
    let edits = edits && !(review && !text.has(&["виправ", "полагодь", "зміни", "додай", "fix", "change", "add"]));
    if review && !edits { kinds.push(AgentProfile::Review); }
    if tests && failing { kinds.push(AgentProfile::TestDiagnosis); }
    if text.has(&["регресійн", "напиши тест", "додай тест", "створи тест", "write a test", "write tests", "add a test", "add tests"]) {
        kinds.push(AgentProfile::RegressionTests);
    }
    if text.has(&["readme", "документац", "documentation"]) { kinds.push(AgentProfile::Documentation); }
    if text.has(&["залежност", "dependenc", "cargo.toml", "cargo.lock"]) { kinds.push(AgentProfile::Dependencies); }
    if text.has(&["benchmark", "бенчмарк"]) { kinds.push(AgentProfile::Performance); }
    match kinds[..] {
        [one] => Some(one),
        [] if !edits && text.has(&["де", "як працю", "поясни", "знайди", "покажи", "where", "how does", "explain"]) => Some(AgentProfile::Navigation),
        _ => Some(AgentProfile::General),
    }
}

/// Чи спирається повідомлення на попереднє. Інакше давня відповідь лише збиває малу модель.
pub(crate) fn is_follow_up(task: &str) -> bool {
    let text = Text::new(task);
    continues(&text) || (text.words.len() <= 12 && text.has(&["це", "цей", "цю", "його", "її", "їх", "них", "ньому", "ній", "it", "this", "that", "them"]))
}

/// Коротке доповнення до попереднього завдання: «а тепер за листопад», «спробуй ще раз».
fn continues(text: &Text) -> bool {
    text.words.len() <= 12
        && text.starts(&[
            "а", "тепер", "ще", "також", "і", "та", "продовж", "продовжуй", "спробуй", "зроби", "додай", "виправ", "перевір", "збережи", "покажи",
            "прибери", "зміни", "порахуй", "знайди", "now", "also", "and", "continue", "try",
        ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use AgentProfile::*;

    fn home() -> Situation {
        Situation { agent: true, web: true, documents: vec!["Договір_оренди.pdf".into(), "витрати.xlsx".into()], ..Default::default() }
    }

    fn project() -> Situation {
        Situation { agent: true, web: true, workspace: true, documents: vec!["README.md".into()], ..Default::default() }
    }

    #[test]
    fn conversation_stays_in_the_chat() {
        for task in [
            "Привіт! Як справи?", "Напиши вірш про зиму", "Переклади англійською: я люблю каву", "Поясни, чому небо синє", "Хто такий Іван Франко?",
            "Виправ помилки в тексті: Я пішов до дому", "Напиши лист орендарю про ремонт", "Нагадай рецепт борщу", "Що таке ідентифікаційний код?",
        ] {
            assert_eq!(choose(task, &home()), None, "{task}");
        }
        for task in ["Привіт!", "Що таке lambda функція у python?", "Порадь фільм на вечір", "Що каже Цивільний кодекс про оренду?"] {
            assert_eq!(choose(task, &project()), None, "{task}");
        }
    }

    #[test]
    fn added_files_of_any_kind_are_read() {
        let at = Situation { documents: vec!["script.py".into(), "журнал сервера.log".into(), "Makefile".into()], ..home() };
        for task in ["Поясни, що робить script.py", "Яка помилка в журнал сервера.log?", "Що збирає makefile?"] {
            assert_eq!(choose(task, &at), Some(Documents), "{task}");
        }
        assert_eq!(choose("Напиши вірш про зиму", &at), None);
    }

    #[test]
    fn work_goes_to_the_right_helper() {
        for (task, helper) in [
            ("Що в договорі оренди сказано про заставу?", Documents),
            ("Скільки ми витратили на їжу? Дивись витрати.xlsx", Documents),
            ("Стисло перекажи документ", Documents),
            ("Скільки я витратив на їжу у файлі витрати.xlsx?", Documents),
            ("Знайди в інтернеті, які є гранти для малого бізнесу", Research),
            ("Сплануй мій тиждень: спорт, англійська, звіт", Organizer),
            ("Нагадай щодня о 9:00 пити воду", Organizer),
            ("Нагадай завтра о 9 оплатити рахунок", Organizer),
            ("Скільки буде 17*23+4?", Organizer),
            ("Порівняй ціни з витрати.xlsx з тими, що в інтернеті", General),
            ("Напиши список покупок і збережи у файл", General),
            ("Агенте, розберися з цим", General),
            ("збережи цей код у sort.cpp", General),
        ] {
            assert_eq!(choose(task, &home()), Some(helper), "{task}");
        }
        for (task, helper) in [
            ("Зроби рев'ю коду", Review),
            ("Зроби рев'ю коду й виправ знайдене", General),
            ("Потрібне рев'ю коду в src/main.rs", Review),
            ("Тест test_add падає, виправ", TestDiagnosis),
            ("Де в проєкті розбирається конфіг?", Navigation),
            ("Онови README.md під нові параметри", Documentation),
            ("Напиши тест на функцію parse", RegressionTests),
            ("Додай функцію sub у src/lib.rs", General),
            ("/tree", General),
        ] {
            assert_eq!(choose(task, &project()), Some(helper), "{task}");
        }
    }

    #[test]
    fn scientific_papers_have_their_own_helper() {
        let paper = |number| crate::papers::Paper { number, title: "Sleep".into(), ..Default::default() };
        let at = Situation { papers: vec![paper(1), paper(2)], ..home() };
        for (task, helper) in [
            ("Знайди наукові статті про вплив сну на пам'ять", Papers),
            ("Знайди статті про квантові точки за останні 5 років", Papers),
            ("Що кажуть дослідження про користь кави?", Papers),
            ("Прочитай статтю 2 і поясни метод", Papers),
            ("Порівняй статті 1 і 2", Papers),
            ("Перекажи https://arxiv.org/abs/1706.03762", Papers),
            ("Стисло перекажи 10.1038/nature14539", Papers),
            ("Знайди в інтернеті статті про ремонт", Research),
            ("Порівняй мої статті за методом", Documents),
        ] {
            assert_eq!(choose(task, &at), Some(helper), "{task}");
        }
        for task in ["Напиши статтю про каву", "Що таке стаття 2 Кримінального кодексу?", "Перекажи новини науки"] {
            assert_eq!(choose(task, &Situation { documents: vec![], ..at_copy(&at) }), None, "{task}");
        }
        assert_eq!(choose("Прочитай статтю 7", &Situation { documents: vec![], ..at_copy(&at) }), None);
    }

    fn at_copy(at: &Situation) -> Situation {
        Situation { agent: at.agent, web: at.web, workspace: at.workspace, documents: at.documents.clone(), previous: at.previous, papers: at.papers.clone() }
    }

    #[test]
    fn short_follow_up_returns_to_the_same_helper() {
        let after = |previous| Situation { previous, ..home() };
        assert_eq!(choose("А за листопад?", &after(Some(Documents))), Some(Documents));
        assert_eq!(choose("А за листопад?", &after(None)), None);
        assert_eq!(choose("Дякую!", &after(Some(Documents))), None);
    }

    #[test]
    fn without_a_ready_model_only_simple_requests_are_done() {
        let at = Situation { agent: false, ..home() };
        assert_eq!(choose("Стисло перекажи документ", &at), None);
        assert_eq!(choose("Нагадай завтра о 9 оплатити рахунок", &at), Some(Organizer));
    }
}
