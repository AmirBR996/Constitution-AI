const form = document.getElementById("query-form");
const input = document.getElementById("query-input");
const sendBtn = document.getElementById("send-btn");
const chatBox = document.getElementById("chat-box");

// Persistent IDs for this browser
function getId(key) {
    let id = localStorage.getItem(key);

    if (!id) {
        id = crypto.randomUUID();
        localStorage.setItem(key, id);
    }

    return id;
}

const userId = getId("rag_user_id");
const threadId = getId("rag_thread_id");


function appendMessage(text, isUser) {
    const msgDiv = document.createElement("div");

    msgDiv.className = `message ${
        isUser ? "user-message" : "bot-message"
    }`;

    msgDiv.textContent = text;

    chatBox.appendChild(msgDiv);
    chatBox.scrollTop = chatBox.scrollHeight;

    return msgDiv;
}


function createAssistantMessage() {
    const msgDiv = document.createElement("div");
    msgDiv.className = "message bot-message";

    const content = document.createElement("div");
    content.className = "message-content";

    msgDiv.appendChild(content);

    chatBox.appendChild(msgDiv);
    chatBox.scrollTop = chatBox.scrollHeight;

    return {
        element: msgDiv,
        content: content
    };
}


function appendSources(message, documents) {
    if (!documents || documents.length === 0) return;

    const details = document.createElement("details");

    const summary = document.createElement("summary");
    summary.textContent = `Retrieved Sources (${documents.length})`;

    details.appendChild(summary);

    documents.forEach((doc, index) => {
        const docDiv = document.createElement("div");
        docDiv.className = "doc-item";

        const content = typeof doc === "string"
            ? doc
            : doc.page_content || JSON.stringify(doc, null, 2);

        docDiv.textContent = `[${index + 1}] ${content}`;

        details.appendChild(docDiv);
    });

    message.appendChild(details);
}


form.addEventListener("submit", async (e) => {

    e.preventDefault();

    const query = input.value.trim();

    if (!query) return;

    appendMessage(query, true);

    input.value = "";
    input.disabled = true;
    sendBtn.disabled = true;

    const assistant = createAssistantMessage();

    try {

        const response = await fetch("/api/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                query: query,
                user_id: userId,
                thread_id: threadId
            })
        });

        if (!response.ok) {
            const error = await response.json();

            assistant.content.textContent =
                `Error: ${error.detail || "Request failed"}`;

            return;
        }

        if (!response.body) {
            throw new Error("Streaming response is not supported");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        let buffer = "";

        while (true) {

            const { value, done } = await reader.read();

            if (done) break;

            buffer += decoder.decode(value, {
                stream: true
            });

            const lines = buffer.split("\n");

            buffer = lines.pop();

            for (const line of lines) {

                if (!line.trim()) continue;

                const event = JSON.parse(line);

                if (event.type === "token") {

                    assistant.content.textContent += event.content;

                } else if (event.type === "sources") {

                    appendSources(
                        assistant.element,
                        event.documents
                    );

                } else if (event.type === "error") {

                    assistant.content.textContent +=
                        `\nError: ${event.content}`;
                }
            }

            chatBox.scrollTop = chatBox.scrollHeight;
        }

        buffer += decoder.decode();

        if (buffer.trim()) {
            const event = JSON.parse(buffer);

            if (event.type === "token") {
                assistant.content.textContent += event.content;
            } else if (event.type === "error") {
                assistant.content.textContent +=
                    `\nError: ${event.content}`;
            }
        }

    } catch (err) {

        assistant.content.textContent +=
            `\nNetwork Error: ${err.message}`;

    } finally {

        input.disabled = false;
        sendBtn.disabled = false;
        input.focus();
    }
});