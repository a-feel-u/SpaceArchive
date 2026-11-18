const form = document.querySelector("form");
const field = document.querySelector("#question");
const reply = document.querySelector("#reply");
const sources = document.querySelector("#sources");
const button = form.querySelector("button");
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
  reply.textContent = "Ищем документы и готовим ответ…";
  reply.scrollIntoView({block: "center"});
  try {
    const response = await fetch("/api/ask", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: field.value.trim()})
    });
    if (!response.ok) throw new Error();
    const result = await response.json();
    reply.textContent = result.answer;
    for (const doc of result.sources) {
      const link = document.createElement("a");
      link.href = doc.url;
      link.textContent = doc.id + " · " + doc.title + " ↗";
      const excerpt = document.createElement("p");
      excerpt.textContent = doc.text;
      sources.append(link, excerpt);
    }
  } catch {
    reply.textContent = "Сервер недоступен. Проверьте запуск и повторите вопрос.";
  } finally {
    button.disabled = false;
  }
};
