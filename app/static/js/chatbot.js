/* ============================================================
   DentAI: Chatbot JavaScript
   Handles chat messaging, history drawer, and AI interaction
   ============================================================ */

// Chat state
const chatState = {
    history: [],
    isLoading: false,
    detectionContext: null,
    resultId: null,
    sessionId: null,
    activeFilter: 'all',
    sessions: [],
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
            session_id: chatState.sessionId || null,
            detection_context: chatState.detectionContext,
            history: chatState.history.slice(-10), // Last 10 messages
        }),
    })
    .then(function(response) { return response.json(); })
    .then(function(data) {
        setLoading(false);

        const response = data.response || 'Maaf, tidak ada respons.';
        addMessage('ai', response);

        // Update active sessionId jika baru dibuat otomatis
        if (data.session_id && !chatState.sessionId && !chatState.resultId) {
            chatState.sessionId = data.session_id;
            window.history.pushState(null, '', '/chat/?session_id=' + encodeURIComponent(data.session_id));
        }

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

// ===== Clear Dynamically Added Messages =====
function clearChatMessages() {
    chatState.history = [];
    if (!chatMessages) return;
    const allMessages = chatMessages.querySelectorAll('.chat-message');
    for (let i = 1; i < allMessages.length; i++) {
        allMessages[i].remove();
    }
    scrollToBottom();
}

// ===== Reset Chat for Active Record or Session =====
function resetChat() {
    const activeTarget = chatState.resultId || chatState.sessionId;
    if (!activeTarget) return;

    if (!confirm('Apakah Dokter yakin ingin mereset seluruh riwayat konsultasi untuk sesi ini? Percakapan baru akan dimulai dari awal.')) {
        return;
    }

    const resetBtn = document.getElementById('btnResetChat');
    if (resetBtn) resetBtn.disabled = true;

    fetch('/chat/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            result_id: chatState.resultId || null,
            session_id: chatState.sessionId || null,
        }),
    })
    .then(function(res) { return res.json(); })
    .then(function(data) {
        if (resetBtn) resetBtn.disabled = false;
        if (data.success) {
            clearChatMessages();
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
    text = text.replace(/(<li>.*<\/li>\n?)+/g, '<ul style="padding-left: 28px; margin: 8px 0 10px 0;">$&</ul>');

    // Numbered lists: lines starting with 1. 2. etc
    text = text.replace(/^(\d+)\.\s+(.+)$/gm, function(match, num, content) {
        return '<li value="' + num + '">' + content + '</li>';
    });
    text = text.replace(/(<li value="\d+">.*<\/li>\n?)+/g, function(match) {
        const firstNumMatch = match.match(/value="(\d+)"/);
        const startVal = firstNumMatch ? firstNumMatch[1] : '1';
        return '<ol start="' + startVal + '" style="padding-left: 28px; margin: 8px 0 10px 0;">' + match + '</ol>';
    });

    // Line breaks -> paragraphs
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

// ===== Drawer: Toggle / Open / Close =====
function toggleChatHistoryDrawer() {
    const drawer = document.getElementById('chatHistoryDrawer');
    const backdrop = document.getElementById('chatHistoryBackdrop');
    if (!drawer || !backdrop) return;

    const isOpen = drawer.classList.contains('open');
    if (isOpen) {
        closeChatHistoryDrawer();
    } else {
        drawer.classList.add('open');
        backdrop.classList.add('active');
        drawer.setAttribute('aria-hidden', 'false');
        loadChatHistorySessions();
    }
}

function closeChatHistoryDrawer() {
    const drawer = document.getElementById('chatHistoryDrawer');
    const backdrop = document.getElementById('chatHistoryBackdrop');
    if (drawer) {
        drawer.classList.remove('open');
        drawer.setAttribute('aria-hidden', 'true');
    }
    if (backdrop) {
        backdrop.classList.remove('active');
    }
}

// ===== Drawer: Filter Sessions =====
function filterDrawerSessions(filter) {
    chatState.activeFilter = filter;
    document.querySelectorAll('.chat-drawer-tab').forEach(function(tab) {
        if (tab.dataset.filter === filter) {
            tab.classList.add('active');
        } else {
            tab.classList.remove('active');
        }
    });
    renderDrawerSessionsList();
}

// ===== Drawer: Load Sessions from Backend =====
function loadChatHistorySessions() {
    const loadingEl = document.getElementById('chatDrawerLoading');
    const listEl = document.getElementById('chatDrawerList');
    const emptyEl = document.getElementById('chatDrawerEmpty');

    if (loadingEl) loadingEl.style.display = 'block';
    if (listEl) listEl.style.display = 'none';
    if (emptyEl) emptyEl.style.display = 'none';

    fetch('/chat/sessions')
        .then(function(res) { return res.json(); })
        .then(function(data) {
            if (loadingEl) loadingEl.style.display = 'none';
            if (data.success && Array.isArray(data.sessions)) {
                chatState.sessions = data.sessions;
                renderDrawerSessionsList();
            } else {
                if (emptyEl) emptyEl.style.display = 'block';
            }
        })
        .catch(function(err) {
            if (loadingEl) loadingEl.style.display = 'none';
            if (emptyEl) emptyEl.style.display = 'block';
            console.error('Failed to load chat sessions:', err);
        });
}

// ===== Drawer: Render Session Cards =====
function renderDrawerSessionsList() {
    const listEl = document.getElementById('chatDrawerList');
    const emptyEl = document.getElementById('chatDrawerEmpty');
    if (!listEl || !emptyEl) return;

    listEl.innerHTML = '';
    const filtered = chatState.sessions.filter(function(s) {
        if (chatState.activeFilter === 'examination') return s.type === 'examination';
        if (chatState.activeFilter === 'general') return s.type === 'general';
        return true;
    });

    if (filtered.length === 0) {
        listEl.style.display = 'none';
        emptyEl.style.display = 'block';
        return;
    }

    emptyEl.style.display = 'none';
    listEl.style.display = 'flex';

    const activeCurrentId = chatState.resultId || chatState.sessionId;

    filtered.forEach(function(item) {
        const card = document.createElement('div');
        const isCurrentActive = (item.session_id === activeCurrentId);
        card.className = 'chat-session-card' + (isCurrentActive ? ' active' : '');
        card.onclick = function() {
            selectChatSession(item.type, item.session_id);
        };

        // Date formatter
        let dateStr = '';
        if (item.created_at) {
            try {
                const d = new Date(item.created_at);
                dateStr = d.toLocaleDateString('id-ID', { day: 'numeric', month: 'short' }) + ', ' +
                          d.toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit' });
            } catch (e) {
                dateStr = item.created_at;
            }
        }

        const badgeClass = item.type === 'examination' ? 'exam' : 'general';
        const badgeLabel = item.type === 'examination' ? ('Pemeriksaan #' + item.id) : 'Konsultasi';

        card.innerHTML = `
            <div class="chat-session-card-header">
                <span class="chat-session-badge ${badgeClass}">${badgeLabel}</span>
                <span class="chat-session-date">${dateStr}</span>
            </div>
            <h4 class="chat-session-title">${item.title || 'Sesi Percakapan'}</h4>
            <p class="chat-session-preview">${item.last_message || item.subtitle || 'Belum ada pesan tersimpan.'}</p>
            <div class="chat-session-card-footer">
                <span>${item.message_count ? item.message_count + ' pesan tersimpan' : 'Sesi aktif'}</span>
                <button type="button"
                        class="chat-session-del-btn"
                        title="Hapus sesi"
                        onclick="event.stopPropagation(); deleteChatSession('${item.type}', '${item.session_id}')"
                        aria-label="Hapus sesi">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <polyline points="3 6 5 6 21 6"></polyline>
                        <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                    </svg>
                </button>
            </div>
        `;
        listEl.appendChild(card);
    });
}

// ===== Select Session Seamlessly (Without Page Reload) =====
function selectChatSession(type, sessionId) {
    closeChatHistoryDrawer();
    setLoading(true);

    fetch('/chat/session/' + encodeURIComponent(sessionId))
        .then(function(res) { return res.json(); })
        .then(function(data) {
            setLoading(false);
            if (!data.success || !data.session) {
                alert('Gagal memuat sesi percakapan.');
                return;
            }

            const session = data.session;
            clearChatMessages();

            if (session.type === 'examination') {
                chatState.resultId = session.id;
                chatState.sessionId = null;
                chatState.detectionContext = session.detection_context || null;

                // Tampilkan dan sesuaikan banner pemeriksaan
                const banner = document.getElementById('activeContextBanner');
                const bannerTitle = document.getElementById('bannerTitle');
                const bannerFindings = document.getElementById('bannerFindings');
                const btnReport = document.getElementById('btnViewReport');

                if (banner) banner.style.display = 'block';
                if (bannerTitle) bannerTitle.textContent = 'Konteks Rekam Pemeriksaan Radiografik: #' + session.id;
                if (bannerFindings) {
                    const findingsStr = session.disease_class && session.disease_class.length ? session.disease_class.join(', ') : 'Tidak terdeteksi kelainan (Normal)';
                    bannerFindings.innerHTML = 'Temuan Terdeteksi: <strong>' + findingsStr + '</strong>';
                }
                if (btnReport) btnReport.href = '/detect/result/' + session.id;

                window.history.pushState(null, '', '/chat/?result_id=' + encodeURIComponent(session.id));
            } else {
                chatState.resultId = null;
                chatState.sessionId = session.id;
                chatState.detectionContext = null;

                // Sembunyikan banner pemeriksaan
                const banner = document.getElementById('activeContextBanner');
                if (banner) banner.style.display = 'none';

                window.history.pushState(null, '', '/chat/?session_id=' + encodeURIComponent(session.id));
            }

            // Render histori pesan yang tersimpan
            initSavedChat(session.chat_history || []);
        })
        .catch(function(err) {
            setLoading(false);
            console.error('Error loading session detail:', err);
            alert('Terjadi kesalahan koneksi saat memuat sesi.');
        });
}

// ===== Start Fresh New Chat Session =====
function startNewChat() {
    closeChatHistoryDrawer();
    chatState.resultId = null;
    chatState.sessionId = null;
    chatState.detectionContext = null;

    const banner = document.getElementById('activeContextBanner');
    if (banner) banner.style.display = 'none';

    clearChatMessages();
    window.history.pushState(null, '', '/chat/');
    if (chatInput) {
        chatInput.value = '';
        chatInput.focus();
    }
}

// ===== Delete / Reset Chat Session =====
function deleteChatSession(type, sessionId) {
    const confirmMsg = type === 'examination'
        ? 'Apakah Dokter yakin ingin mereset riwayat percakapan untuk pemeriksaan ini?'
        : 'Apakah Dokter yakin ingin menghapus sesi konsultasi umum ini?';
    if (!confirm(confirmMsg)) return;

    fetch('/chat/session/' + encodeURIComponent(sessionId), {
        method: 'DELETE',
        headers: { 'Content-Type': 'application/json' },
    })
    .then(function(res) { return res.json(); })
    .then(function(data) {
        if (data.success) {
            if (chatState.resultId === sessionId || chatState.sessionId === sessionId) {
                startNewChat();
            } else {
                loadChatHistorySessions();
            }
        } else {
            alert('Gagal menghapus sesi: ' + (data.message || 'Terjadi kesalahan'));
        }
    })
    .catch(function(err) {
        console.error('Delete session error:', err);
        alert('Terjadi kesalahan koneksi saat menghapus sesi.');
    });
}

// ===== Loading State =====
function setLoading(loading) {
    chatState.isLoading = loading;
    if (chatSend) chatSend.disabled = loading;
    if (chatInput) chatInput.disabled = loading;

    if (typingIndicator) {
        if (loading) {
            typingIndicator.classList.add('visible');
        } else {
            typingIndicator.classList.remove('visible');
        }
    }

    scrollToBottom();
}

// ===== Scroll to Bottom =====
function scrollToBottom() {
    setTimeout(function() {
        if (chatMessages) {
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
    }, 50);
}

// ===== Enter Key to Send =====
if (chatInput) {
    chatInput.addEventListener('keydown', function(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });
}

// ===== Quick Questions =====
function askQuick(question) {
    if (!chatInput) return;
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
    if (container) {
        if (container.dataset.resultId) {
            chatState.resultId = container.dataset.resultId;
        }
        if (container.dataset.sessionId) {
            chatState.sessionId = container.dataset.sessionId;
        }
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
