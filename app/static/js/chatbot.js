/* ============================================================
   DentAI: Chatbot JavaScript
   Handles chat messaging, history, and AI interaction
   ============================================================ */

// Chat state
const chatState = {
    history: [],
    isLoading: false,
    detectionContext: null,
    resultId: null,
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
            result_id: chatState.resultId || null,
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
        if (data.saved_history && Array.isArray(data.saved_history)) {
            chatState.history = data.saved_history;
        } else {
            chatState.history.push({ role: 'model', content: response });
        }
    })
    .catch(function(error) {
        setLoading(false);
        addMessage('ai', 'Maaf, terjadi kesalahan koneksi. Silakan coba lagi.');
        console.error('Chat error:', error);
    });
}

// ===== Initialize Saved Chat History =====
function initSavedChat(savedHistory) {
    if (!savedHistory || !Array.isArray(savedHistory) || savedHistory.length === 0) return;

    chatState.history = savedHistory.slice();

    savedHistory.forEach(function(item) {
        if (!item || !item.content) return;
        const role = (item.role === 'model' || item.role === 'assistant') ? 'ai' : 'user';
        addMessage(role, item.content);
    });

    scrollToBottom();
}

// ===== Reset Chat for Active Record =====
function resetChat() {
    if (!chatState.resultId) return;

    if (!confirm('Apakah Dokter yakin ingin mereset seluruh riwayat konsultasi untuk rekam ini? Percakapan baru akan dimulai dari awal.')) {
        return;
    }

    const resetBtn = document.getElementById('btnResetChat');
    if (resetBtn) resetBtn.disabled = true;

    fetch('/chat/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ result_id: chatState.resultId }),
    })
    .then(function(res) { return res.json(); })
    .then(function(data) {
        if (resetBtn) resetBtn.disabled = false;
        if (data.success) {
            chatState.history = [];
            // Remove all dynamically added messages, leaving only the initial welcome message
            const allMessages = chatMessages.querySelectorAll('.chat-message');
            for (let i = 1; i < allMessages.length; i++) {
                allMessages[i].remove();
            }
            scrollToBottom();
        } else {
            alert('Gagal mereset percakapan: ' + (data.message || 'Terjadi kesalahan'));
        }
    })
    .catch(function(err) {
        if (resetBtn) resetBtn.disabled = false;
        console.error('Reset chat error:', err);
        alert('Terjadi kesalahan koneksi saat mereset riwayat.');
    });
}

// ===== Add Message to UI =====
function addMessage(role, content) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'chat-message ' + role;

    const avatar = document.createElement('div');
    avatar.className = 'chat-avatar';
    if (role === 'user') {
        avatar.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>';
    } else {
        avatar.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2C8.5 2 6 4.5 6 8c0 2.5 1 5.5 2 9 1 3.5 1.5 5 4 5s3-1.5 4-5c1-3.5 2-6.5 2-9 0-3.5-2.5-6-6-6z"/></svg>';
    }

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
    if (!text) return '';

    // Headers: ### text -> <h4>text</h4>, ## text -> <h3>text</h3>
    text = text.replace(/^###\s+(.+)$/gm, '<h4>$1</h4>');
    text = text.replace(/^##\s+(.+)$/gm, '<h3>$1</h3>');

    // Horizontal rule: ---
    text = text.replace(/^---$/gm, '<hr>');

    // Blockquote: > text
    text = text.replace(/^>\s*(.+)$/gm, '<blockquote>$1</blockquote>');

    // Bold: **text**
    text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    // Italic: *text*
    text = text.replace(/\*(.*?)\*/g, '<em>$1</em>');

    // Bullet lists: lines starting with - or • or *
    text = text.replace(/^[\-•\*]\s+(.+)$/gm, '<li>$1</li>');
    text = text.replace(/(<li>.*<\/li>\n?)+/g, '<ul style="padding-left: 28px; margin: 8px 0 10px 0;">$&</ul>');    // Numbered lists: lines starting with 1. 2. etc
    text = text.replace(/^(\d+)\.\s+(.+)$/gm, function(match, num, content) {
        return '<li value="' + num + '">' + content + '</li>';
    });
    text = text.replace(/(<li value="\d+">.*<\/li>\n?)+/g, function(match) {
        const firstNumMatch = match.match(/value="(\d+)"/);
        const startVal = firstNumMatch ? firstNumMatch[1] : '1';
        return '<ol start="' + startVal + '" style="padding-left: 28px; margin: 8px 0 10px 0;">' + match + '</ol>';
    });

    // Line breaks → paragraphs
    var paragraphs = text.split('\n\n');
    text = paragraphs.map(function(p) {
        p = p.trim();
        if (!p) return '';
        if (p.startsWith('<h') || p.startsWith('<ul>') || p.startsWith('<ol') || p.startsWith('<li') || p.startsWith('<hr>') || p.startsWith('<blockquote>')) return p;
        return '<p style="margin: 0 0 8px 0;">' + p.replace(/\n/g, '<br>') + '</p>';
    }).join('');

    return text;
}

// ===== Toggle Expand / Maximize Chat Card =====
function toggleChatExpand() {
    const layout = document.getElementById('chatLayoutContainer');
    const btn = document.getElementById('btnToggleExpand');
    if (!layout || !btn) return;

    const isExpanded = layout.classList.toggle('is-expanded');
    const iconMax = btn.querySelector('.icon-maximize');
    const iconMin = btn.querySelector('.icon-minimize');

    if (isExpanded) {
        if (iconMax) iconMax.style.display = 'none';
        if (iconMin) iconMin.style.display = 'block';
        btn.setAttribute('title', 'Kecilkan Tampilan (Normal)');
        localStorage.setItem('dentai_chat_expanded', 'true');
    } else {
        if (iconMax) iconMax.style.display = 'block';
        if (iconMin) iconMin.style.display = 'none';
        btn.setAttribute('title', 'Perbesar Tampilan (Lebar Penuh)');
        localStorage.setItem('dentai_chat_expanded', 'false');
    }
    scrollToBottom();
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

// ===== Auto-Initialize from Dataset & Saved JSON Script =====
document.addEventListener('DOMContentLoaded', function() {
    const container = document.getElementById('chatContainer');
    if (container && container.dataset.resultId) {
        chatState.resultId = container.dataset.resultId;
    }

    const savedDataEl = document.getElementById('savedChatData');
    if (savedDataEl && savedDataEl.textContent.trim()) {
        try {
            const historyData = JSON.parse(savedDataEl.textContent.trim());
            initSavedChat(historyData);
        } catch (e) {
            console.error('Failed to parse saved chat history:', e);
        }
    }

    // Restore expand state if previously set by user
    if (localStorage.getItem('dentai_chat_expanded') === 'true') {
        const layout = document.getElementById('chatLayoutContainer');
        const btn = document.getElementById('btnToggleExpand');
        if (layout && btn) {
            layout.classList.add('is-expanded');
            const iconMax = btn.querySelector('.icon-maximize');
            const iconMin = btn.querySelector('.icon-minimize');
            if (iconMax) iconMax.style.display = 'none';
            if (iconMin) iconMin.style.display = 'block';
            btn.setAttribute('title', 'Kecilkan Tampilan (Normal)');
        }
    }
});
