// ==========================================================
// AI-Driven Phishing Email Detection System
// Theme Toggle Script
// Developed by Vaishnavi Sherkar
// ==========================================================

// Get Theme Toggle Button
const themeToggle = document.getElementById("theme-toggle");

// Check Saved Theme
const savedTheme = localStorage.getItem("theme");

// Apply Saved Theme
if (savedTheme === "dark") {

    document.body.classList.add("dark");

    themeToggle.textContent = "☀️";

} else {

    themeToggle.textContent = "🌙";
}

// Toggle Theme
themeToggle.addEventListener("click", () => {

    document.body.classList.toggle("dark");

    // If Dark Mode
    if (document.body.classList.contains("dark")) {

        localStorage.setItem("theme", "dark");

        themeToggle.textContent = "☀️";

    }

    // If Light Mode
    else {

        localStorage.setItem("theme", "light");

        themeToggle.textContent = "🌙";

    }

});