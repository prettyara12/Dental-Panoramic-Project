/* ============================================================
   DentAI: Main JavaScript
   Navigation toggle, modal control, keyboard handling, utilities
   ============================================================ */

document.addEventListener('DOMContentLoaded', function() {

    // ===== Mobile Navigation Toggle =====
    const navToggle = document.getElementById('navToggle');
    const navLinks = document.getElementById('navLinks');

    if (navToggle && navLinks) {
        navToggle.addEventListener('click', function() {
            const isOpened = navLinks.classList.toggle('active');
            navToggle.setAttribute('aria-expanded', isOpened ? 'true' : 'false');
        });

        // Close nav when clicking outside
        document.addEventListener('click', function(e) {
            if (!navToggle.contains(e.target) && !navLinks.contains(e.target)) {
                navLinks.classList.remove('active');
                navToggle.setAttribute('aria-expanded', 'false');
            }
        });

        // Close nav when clicking a link
        navLinks.querySelectorAll('.nav-link').forEach(function(link) {
            link.addEventListener('click', function() {
                navLinks.classList.remove('active');
                navToggle.setAttribute('aria-expanded', 'false');
            });
        });
    }

    // ===== User Profile Dropdown Navigation =====
    const navUserBtn = document.getElementById('navUserBtn');
    const navUserMenu = document.getElementById('navUserMenu');
    const navUserDropdown = document.getElementById('navUserDropdown');

    if (navUserBtn && navUserMenu) {
        navUserBtn.addEventListener('click', function(e) {
            e.stopPropagation();
            const isOpen = navUserMenu.classList.toggle('show');
            navUserBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
            navUserBtn.classList.toggle('active', isOpen);
        });

        // Close dropdown when clicking outside
        document.addEventListener('click', function(e) {
            if (navUserDropdown && !navUserDropdown.contains(e.target)) {
                navUserMenu.classList.remove('show');
                navUserBtn.setAttribute('aria-expanded', 'false');
                navUserBtn.classList.remove('active');
            }
        });

        // Close dropdown when pressing Escape (R-32)
        document.addEventListener('keydown', function(e) {
            if (e.key === 'Escape' && navUserMenu.classList.contains('show')) {
                navUserMenu.classList.remove('show');
                navUserBtn.setAttribute('aria-expanded', 'false');
                navUserBtn.classList.remove('active');
                navUserBtn.focus();
            }
        });

        // Close dropdown when clicking any item inside menu
        navUserMenu.querySelectorAll('.nav-user-menu-item').forEach(function(item) {
            item.addEventListener('click', function() {
                navUserMenu.classList.remove('show');
                navUserBtn.setAttribute('aria-expanded', 'false');
                navUserBtn.classList.remove('active');
            });
        });
    }

    // ===== Auto-dismiss Flash Messages =====
    const flashMessages = document.querySelectorAll('.flash-message');
    flashMessages.forEach(function(msg) {
        setTimeout(function() {
            msg.style.opacity = '0';
            msg.style.transition = 'opacity 300ms ease';
            setTimeout(function() { msg.remove(); }, 320);
        }, 5000);
    });

    // ===== Global Modal Functions =====
    window.showLogoutModal = function() {
        const modal = document.getElementById('logoutModal');
        if (modal) {
            modal.classList.add('visible');
        }
    };

    window.hideLogoutModal = function() {
        const modal = document.getElementById('logoutModal');
        if (modal) {
            modal.classList.remove('visible');
        }
    };

    // Close modal on Escape key press (R-32)
    document.addEventListener('keydown', function(e) {
        if (e.key === 'Escape') {
            const logoutModal = document.getElementById('logoutModal');
            if (logoutModal && logoutModal.classList.contains('visible')) {
                hideLogoutModal();
            }
        }
    });

    // Close modal on backdrop click
    const logoutModal = document.getElementById('logoutModal');
    if (logoutModal) {
        logoutModal.addEventListener('click', function(e) {
            if (e.target === this) {
                hideLogoutModal();
            }
        });
    }

    // ===== Toggle Classes Grid on Homepage (F-10) =====
    window.toggleClassesGrid = function() {
        var extraCards = document.querySelectorAll('.class-card-extra');
        var btnText = document.getElementById('toggleClassesBtnText');
        if (!extraCards.length) return;
        var isHidden = window.getComputedStyle(extraCards[0]).display === 'none';
        extraCards.forEach(function(card) {
            card.style.display = isHidden ? 'flex' : 'none';
        });
        if (btnText) {
            var total = btnText.getAttribute('data-total') || '';
            btnText.textContent = isHidden ? 'Tampilkan Lebih Sedikit' : ('Lihat Semua ' + (total ? total + ' ' : '') + 'Kelas');
        }
    };

    // ===== Class Radiograph Detail Modal =====
    window.openClassDetailModal = function(data) {
        var modal = document.getElementById('classDetailModal');
        if (!modal) return;

        // Jika dipanggil dengan objek data atau elemen
        if (typeof data === 'string') {
            try {
                data = JSON.parse(data);
            } catch (e) {
                console.error("Invalid class data:", e);
                return;
            }
        }

        var badge = document.getElementById('modalClassBadge');
        var cat = document.getElementById('modalClassCategory');
        var title = document.getElementById('modalClassTitle');
        var img = document.getElementById('modalClassImage');
        var imgLink = document.getElementById('modalClassImageLink');
        var desc = document.getElementById('modalClassDescription');

        if (badge) badge.textContent = data.order_label || 'Kelas';
        if (cat) cat.textContent = data.category || 'Kondisi Klinis';
        if (title) title.textContent = data.display_name || data.name || 'Detail Radiograf';
        if (desc) desc.textContent = data.description || '';
        
        var fullImageUrl = data.image_url || '';
        if (img) {
            img.src = fullImageUrl;
            img.alt = 'Radiograf ' + (data.display_name || data.name);
        }
        if (imgLink) {
            imgLink.href = fullImageUrl;
        }

        modal.classList.add('visible');
        document.body.style.overflow = 'hidden';
    };

    window.closeClassDetailModal = function() {
        var modal = document.getElementById('classDetailModal');
        if (!modal) return;
        modal.classList.remove('visible');
        document.body.style.overflow = '';
    };

    // Event delegation untuk klik kartu kelas di homepage
    var classesGrid = document.getElementById('classesGrid');
    if (classesGrid) {
        classesGrid.addEventListener('click', function(e) {
            var card = e.target.closest('.class-card-item');
            if (!card) return;
            openClassDetailModal({
                order_label: card.dataset.order,
                name: card.dataset.name,
                display_name: card.dataset.displayName,
                category: card.dataset.category,
                description: card.dataset.description,
                image_url: card.dataset.imageUrl
            });
        });

        classesGrid.addEventListener('keydown', function(e) {
            if (e.key === 'Enter' || e.key === ' ') {
                var card = e.target.closest('.class-card-item');
                if (card) {
                    e.preventDefault();
                    card.click();
                }
            }
        });
    }

    // ESC dan Backdrop click handler untuk modal detail kelas
    var classModal = document.getElementById('classDetailModal');
    if (classModal) {
        classModal.addEventListener('click', function(e) {
            if (e.target === this) {
                closeClassDetailModal();
            }
        });
    }

    document.addEventListener('keydown', function(e) {
        if (e.key === 'Escape') {
            var modal = document.getElementById('classDetailModal');
            if (modal && modal.classList.contains('visible')) {
                closeClassDetailModal();
            }
        }
    });

    // ===== Toggle Target Classes List on Detect Page (F-10) =====
    window.toggleTargetClassesList = function() {
        var listEl = document.getElementById('targetClassesList');
        var btn = document.getElementById('btnToggleTargetClasses');
        if (!listEl) return;
        var isHidden = listEl.style.display === 'none';
        listEl.style.display = isHidden ? 'block' : 'none';
        if (btn) {
            btn.textContent = isHidden ? 'Sembunyikan' : 'Tampilkan Daftar';
            btn.setAttribute('aria-expanded', isHidden ? 'true' : 'false');
        }
    };

});

