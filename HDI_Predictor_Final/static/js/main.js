const sampleButtons = document.querySelectorAll("[data-sample]");

sampleButtons.forEach((button) => {
    button.addEventListener("click", () => {
        const sample = JSON.parse(button.dataset.sample);
        Object.entries(sample).forEach(([key, value]) => {
            const input = document.querySelector(`[name="${key}"]`);
            if (input) {
                input.value = value;
            }
        });
    });
});

const forms = document.querySelectorAll(".prediction-form");

forms.forEach((form) => {
    form.addEventListener("submit", () => {
        const submitButton = form.querySelector('button[type="submit"]');
        if (submitButton) {
            submitButton.textContent = "Predicting...";
            submitButton.disabled = true;
        }
    });
});

