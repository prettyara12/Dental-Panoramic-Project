/* ============================================================
   DentAI — Chatbot JavaScript
   Handles chat messaging, history, and AI interaction
   ============================================================ */

// Chat state
const chatState = {
    history: [],
    isLoading: false,
    detectionContext: null,
};

// DOM elements
const chatMessages = document.getElementById('chatMessages');
const chatInput = document.getElementById('chatInput');
const chatSend = document.getElementById('chatSend');
const typingIndicator = document.getElementById('typingIndicator');

// ===== Send Message =====
function sendMessage() {
    const message = chatInput.value.trim();
    if (!message || chatState.isLoading) return;

    // Add user message to UI
    addMessage('user', message);
    chatInput.value = '';

    // Save to history
    chatState.history.push({ role: 'user', content: message });

    // Show typing indicator
    setLoading(true);

    // Send to API
    fetch('/chat/send', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            message: message,
            detection_context: chatState.detectionContext,
            history: chatState.history.slice(-10), // Last 10 messages
        }),
    })
    .then(function(response) { return response.json(); })
    .then(function(data) {
        setLoading(false);

        const response = data.response || 'Maaf, tidak ada respons.';
        addMessage('ai', response);

        // Save AI response to history
        chatState.history.push({ role: 'model', content: response });
    })
    .catch(function(error) {
        setLoading(false);
        addMessage('ai', 'Maaf, terjadi kesalahan koneksi. Silakan coba lagi.');
        console.error('Chat error:', error);
    });
}

// ===== Add Message to UI =====
function addMessage(role, content) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'chat-message ' + role;

    const avatar = document.createElement('div');
    avatar.className = 'chat-avatar';
    avatar.textContent = role === 'user' ? '👤' : '🤖';

    const bubble = document.createElement('div');
    bubble.className = 'chat-bubble';
    bubble.innerHTML = formatMessage(content);

    messageDiv.appendChild(avatar);
    messageDiv.appendChild(bubble);

    chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

// ===== Format Message (Markdown-like) =====
function formatMessage(text) {
    // Bold: **text**
    text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    // Italic: *text*
    text = text.replace(/\*(.*?)\*/g, '<em>$1</em>');

    // Bullet lists: lines starting with - or •
    text = text.replace(/^[\-•]\s(.+)$/gm, '<li>$1</li>');
    text = text.replace(/(<li>.*<\/li>\n?)+/g, '<ul>$&</ul>');

    // Numbered lists: lines starting with 1. 2. etc
    text = text.replace(/^\d+\.\s(.+)$/gm, '<li>$1</li>');

    // Line breaks → paragraphs
    var paragraphs = text.split('\n\n');
    text = paragraphs.map(function(p) {
        p = p.trim();
        if (!p) return '';
        if (p.startsWith('<ul>') || p.startsWith('<ol>') || p.startsWith('<li>')) return p;
        return '<p>' + p.replace(/\n/g, '<br>') + '</p>';
    }).join('');

    return text;
}

// ===== Loading State =====
function setLoading(loading) {
    chatState.isLoading = loading;
    chatSend.disabled = loading;
    chatInput.disabled = loading;

    if (loading) {
        typingIndicator.classList.add('visible');
    } else {
        typingIndicator.classList.remove('visible');
    }

    scrollToBottom();
}

// ===== Scroll to Bottom =====
function scrollToBottom() {
    setTimeout(function() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }, 50);
}

// ===== Enter Key to Send =====
chatInput.addEventListener('keydown', function(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

// ===== Quick Questions =====
function askQuick(question) {
    chatInput.value = question;
    sendMessage();
}

// ===== Set Detection Context =====
function setDetectionContext(context) {
    chatState.detectionContext = context;
}
