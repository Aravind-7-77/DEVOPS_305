const form = document.getElementById("auth-form");
const usernameInput = document.getElementById("auth-username");
const passwordInput = document.getElementById("auth-password");
const confirmPasswordInput = document.getElementById("auth-confirm-password");
const confirmPasswordGroup = document.getElementById("confirm-password-group");
const errorMessage = document.getElementById("auth-error");
const submitButton = document.getElementById("auth-submit");
const switchPrompt = document.getElementById("auth-switch-prompt");
const switchButton = document.getElementById("auth-switch-button");
const title = document.getElementById("auth-title");
const description = document.getElementById("auth-description");

let isRegistering = false;

function updateAuthMode() {
  title.textContent = isRegistering ? "Create your account" : "Welcome back";
  description.textContent = isRegistering
    ? "Create an account to keep your conversations private."
    : "Sign in to continue to your NLP Knowledge Assistant.";
  submitButton.textContent = isRegistering ? "Create account" : "Sign in";
  switchPrompt.textContent = isRegistering ? "Already have an account?" : "New here?";
  switchButton.textContent = isRegistering ? "Sign in" : "Create an account";
  confirmPasswordGroup.hidden = !isRegistering;
  confirmPasswordInput.required = isRegistering;
  passwordInput.autocomplete = isRegistering ? "new-password" : "current-password";
  errorMessage.textContent = "";
}

switchButton.addEventListener("click", () => {
  isRegistering = !isRegistering;
  updateAuthMode();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorMessage.textContent = "";

  if (isRegistering && passwordInput.value !== confirmPasswordInput.value) {
    errorMessage.textContent = "Passwords do not match.";
    confirmPasswordInput.focus();
    return;
  }

  submitButton.disabled = true;
  submitButton.textContent = isRegistering ? "Creating account..." : "Signing in...";

  try {
    const response = await fetch(`/api/auth/${isRegistering ? "register" : "login"}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: usernameInput.value.trim(),
        password: passwordInput.value,
      }),
    });
    const result = await response.json();
    if (!response.ok) {
      errorMessage.textContent = result.error || "Authentication failed. Please try again.";
      return;
    }
    window.location.assign("/");
  } catch (error) {
    errorMessage.textContent = "Could not connect to the local server. Please try again.";
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = isRegistering ? "Create account" : "Sign in";
  }
});
