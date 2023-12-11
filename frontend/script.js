document.addEventListener('DOMContentLoaded', () => {
    // Dropzone Initializations
    function setupDropzone(dropId, inputId, labelId) {
        const dropZone = document.getElementById(dropId);
        const fileInput = document.getElementById(inputId);
        const fileLabel = document.getElementById(labelId);

        dropZone.addEventListener('click', () => fileInput.click());
        
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });
        
        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('dragover');
        });
        
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
                fileLabel.textContent = fileInput.files[0].name;
            }
        });

        fileInput.addEventListener('change', () => {
            if (fileInput.files.length) {
                fileLabel.textContent = fileInput.files[0].name;
            }
        });
    }

    setupDropzone('enroll-drop', 'enroll-file', 'enroll-filename');
    setupDropzone('verify-drop', 'verify-file', 'verify-filename');

    // Async Fetch Handlers
    async function handleApiCall(url, formData, btn, statusEl, isVerification=false) {
        btn.classList.add('button-loading');
        statusEl.textContent = '';
        statusEl.className = 'status-msg';

        try {
            const response = await fetch(url, {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || 'Exception Occurred in the API');
            }

            if (isVerification) {
                showModal(data);
            } else {
                statusEl.textContent = data.message;
                statusEl.classList.add('success');
            }
        } catch (error) {
            statusEl.textContent = error.message;
            statusEl.classList.add('error');
        } finally {
            btn.classList.remove('button-loading');
        }
    }

    // Modal Operations
    const modal = document.getElementById('results-modal');
    const closeBtn = document.getElementById('close-modal');
    const modalTitle = document.getElementById('modal-title');
    const modalDesc = document.getElementById('modal-desc');
    const scoreVal = document.getElementById('score-value');

    function showModal(data) {
        modal.classList.add('visible');
        if (data.verified) {
            modalTitle.textContent = "Identity Verified";
            modalTitle.style.color = "var(--accent)";
        } else {
            modalTitle.textContent = "Verification Failed";
            modalTitle.style.color = "var(--text-error)";
        }
        scoreVal.textContent = data.log_likelihood_ratio.toFixed(2);
        scoreVal.className = 'score-value';
        modalDesc.innerHTML = `Speaker: <strong>${data.speaker_id}</strong><br>Identity Score: ${data.identity_score.toFixed(2)}<br>Background Score: ${data.background_score.toFixed(2)}`;
    }

    closeBtn.addEventListener('click', () => {
        modal.classList.remove('visible');
    });

    // Event Bindings
    document.getElementById('enroll-btn').addEventListener('click', () => {
        const id = document.getElementById('enroll-id').value;
        const file = document.getElementById('enroll-file').files[0];
        const status = document.getElementById('enroll-status');
        
        if(!id || !file) {
            status.textContent = 'Please provide an ID and a .WAV audio file.';
            status.className = 'status-msg error';
            return;
        }

        const formData = new FormData();
        formData.append('file', file);
        handleApiCall(`/enroll/${id}`, formData, document.getElementById('enroll-btn'), status);
    });

    document.getElementById('verify-btn').addEventListener('click', () => {
        const id = document.getElementById('verify-id').value;
        const file = document.getElementById('verify-file').files[0];
        const status = document.getElementById('verify-status');
        
        if(!id || !file) {
            status.textContent = 'Please provide the Claimed Target ID and a .WAV audio file.';
            status.className = 'status-msg error';
            return;
        }

        const formData = new FormData();
        formData.append('file', file);
        handleApiCall(`/verify/${id}`, formData, document.getElementById('verify-btn'), status, true);
    });
});
