const form = document.getElementById("query-form");
const input = document.getElementById("query-input");
const sendBtn = document.getElementById("send-btn");
const chatBox = document.getElementById("chat-box");

function appendMessage(text, isUser, documents = []) {
    const msgDiv = document.createElement("div");
    msgDiv.className = `message ${isUser ? "user-message" : "bot-message"}`;
    msgDiv.textContent = text;

    if (!isUser && documents.length > 0) {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = `Retrieved Sources (${documents.length})`;
        details.appendChild(summary);

        documents.forEach((doc, index) => {
            const docDiv = document.createElement("div");
            docDiv.className = "doc-item";
            const content = typeof doc === "string" ? doc : JSON.stringify(doc, null, 2);
            docDiv.textContent = `[${index + 1}] ${content}`;
            details.appendChild(docDiv);
        });

        msgDiv.appendChild(details);
    }

    chatBox.appendChild(msgDiv);
    chatBox.scrollTop = chatBox.scrollHeight;
    return msgDiv;
}

form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = input.value.trim();
    if (!query) return;

    appendMessage(query, true);
    input.value = "";
    input.disabled = true;
    sendBtn.disabled = true;

    const loadingMsg = appendMessage("Thinking...", false);

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query })
        });

        const data = await response.json();
        loadingMsg.remove();

        if (!response.ok) {
            appendMessage(`Error: ${data.detail || "Request failed"}`, false);
        } else {
            appendMessage(data.answer, false, data.documents || []);
        }
    } catch (err) {
        loadingMsg.remove();
        appendMessage(`Network Error: ${err.message}`, false);
    } finally {
        input.disabled = false;
        sendBtn.disabled = false;
        input.focus();
    }
});