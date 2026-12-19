const form = document.querySelector("form");
const field = document.querySelector("#question");
const reply = document.querySelector("#reply");
const status = document.querySelector("#reply-status");
const sources = document.querySelector("#sources");
const button = form.querySelector("button");
const statuses = {
  answered: "Ответ по источникам",
  partial: "Частичный ответ",
  insufficient_evidence: "Недостаточно данных",
  generation_unavailable: "Модель недоступна"
};

document.querySelectorAll(".suggestions a").forEach(link => {
  link.onclick = event => {
    event.preventDefault();
    if (button.disabled) return;
    field.value = link.textContent.replace("↗", "").trim();
    form.requestSubmit();
  };
});

form.onsubmit = async event => {
  event.preventDefault();
  if (button.disabled || !field.value.trim()) return;
  button.disabled = true;
  sources.replaceChildren();
  status.hidden = true;
  reply.textContent = "Ищем документы и готовим ответ…";
  reply.scrollIntoView({block: "center"});
  try {
    const response = await fetch("/api/ask", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: field.value.trim()})
    });
    if (!response.ok) throw new Error();
    const result = await response.json();
    status.hidden = false;
    status.textContent = statuses[result.status] || "";
    reply.textContent = result.answer;
    const ordered = [...result.sources].sort((a, b) => Number(b.used) - Number(a.used));
    for (const doc of ordered) {
      const card = document.createElement("article");
      card.dataset.used = String(doc.used);
      const link = document.createElement("a");
      link.href = doc.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = doc.id + " · " + doc.title + " ↗";
      const label = document.createElement("small");
      label.textContent = doc.used ? "Использован в ответе" :
        doc.retrieval === "related" ? "Связанный материал" : "Результат BM25";
      const excerpt = document.createElement("p");
      excerpt.textContent = doc.text;
      card.append(link, label, excerpt);
      sources.append(card);
    }
    if (!ordered.length) sources.textContent = "Подходящих документов нет.";
  } catch {
    reply.textContent = "Сервер недоступен. Проверьте запуск и повторите вопрос.";
  } finally {
    button.disabled = false;
  }
};
