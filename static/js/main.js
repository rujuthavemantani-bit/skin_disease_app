const fileInput   = document.getElementById("fileInput");
const dropZone    = document.getElementById("dropZone");
const previewWrap = document.getElementById("previewWrap");
const preview     = document.getElementById("preview");
const removeBtn   = document.getElementById("removeBtn");

if (fileInput) {
  fileInput.addEventListener("change", function () {
    if (this.files[0]) showPreview(this.files[0]);
  });
}

if (removeBtn) {
  removeBtn.addEventListener("click", function () {
    fileInput.value = "";
    previewWrap.style.display = "none";
    dropZone.style.display = "block";
  });
}

if (dropZone) {
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.style.borderColor = "#00d4aa";
  });
  dropZone.addEventListener("dragleave", () => {
    dropZone.style.borderColor = "";
  });
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.style.borderColor = "";
    const file = e.dataTransfer.files[0];
    if (file) { fileInput.files = e.dataTransfer.files; showPreview(file); }
  });
}

function showPreview(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    preview.src = e.target.result;
    previewWrap.style.display = "block";
    dropZone.style.display = "none";
  };
  reader.readAsDataURL(file);
}