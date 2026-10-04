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

});
