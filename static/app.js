const { createApp } = Vue;

createApp({
  data() {
    return {
      presets: [],
      selectedPreset: '',
      currentPreset: null,
      files: [],
      jobName: '',
      bookTitle: '',
      selectedRoomTone: '',
      roomToneFiles: [],
      currentJobId: null,
      previewFileIdx: 0,
      previewStart: 0,
      previewDuration: 30,
      previewUrl: '',
      processing: false,
      manifest: null,
      log: [],
      polling: null
    };
  },
  computed: {
    canPreview() {
      return this.files.length > 0 && this.selectedPreset && this.currentJobId;
    },
    canProcess() {
      return this.files.length > 0 && this.selectedPreset && !this.processing && this.currentJobId;
    }
  },
  methods: {
    async fetchPresets() {
      const res = await fetch('/api/presets');
      this.presets = await res.json();
    },
    async onPresetChange() {
      if (!this.selectedPreset) { this.currentPreset = null; return; }
      const res = await fetch(`/api/presets/${this.selectedPreset}`);
      this.currentPreset = await res.json();
      this.createJob();
    },
    async fetchRoomTone() {
      const res = await fetch('/api/room-tone');
      this.roomToneFiles = await res.json();
    },
    async createJob() {
      // Create or update the current job
      const res = await fetch('/api/jobs', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          preset: this.selectedPreset,
          book_title: this.bookTitle || 'Audio',
          room_tone: this.selectedRoomTone || null,
          chain: []
        })
      });
      const data = await res.json();
      this.currentJobId = data.job_id;
      this.log.push({ t: new Date().toLocaleTimeString(), m: `Job ${data.job_id} created` });

      // Upload files if we have any
      if (this.files.length > 0) this.uploadFiles();
    },
    async uploadFiles() {
      if (!this.currentJobId) return;
      const paths = this.files.map(f => f.path || f.name);
      const res = await fetch(`/api/jobs/${this.currentJobId}/files`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ files: paths })
      });
      const data = await res.json();
      this.log.push({ t: new Date().toLocaleTimeString(), m: `Uploaded ${data.count} files (${data.total} total)` });
    },
    onDrop(e) {
      const newFiles = Array.from(e.dataTransfer.files).filter(f => {
        const ext = f.name.split('.').pop().toLowerCase();
        return ['wav', 'aiff', 'aif', 'mp3'].includes(ext);
      });
      this.files = [...this.files, ...newFiles.slice(0, 200)];
      if (this.currentJobId) this.uploadFiles();
    },
    onFileSelect(e) {
      this.files = Array.from(e.target.files).slice(0, 200);
      if (this.currentJobId) this.uploadFiles();
    },
    async doPreview() {
      if (!this.currentJobId || this.files.length === 0) return;
      this.log.push({ t: new Date().toLocaleTimeString(), m: `Previewing file ${this.previewFileIdx + 1}...` });
      const res = await fetch(`/api/jobs/${this.currentJobId}/preview`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          file_index: this.previewFileIdx,
          start_secs: this.previewStart,
          duration_secs: this.previewDuration
        })
      });
      if (!res.ok) {
        const err = await res.json();
        this.log.push({ t: new Date().toLocaleTimeString(), m: `Preview error: ${err.error}` });
        return;
      }
      const data = await res.json();
      this.previewUrl = data.preview_url;
      // Trigger playback
      this.$nextTick(() => {
        const player = document.getElementById('previewPlayer');
        if (player) player.load();
      });
    },
    async startBatch() {
      if (!this.currentJobId || this.processing) return;
      this.processing = true;
      this.log.push({ t: new Date().toLocaleTimeString(), m: `Starting batch process...` });

      const res = await fetch(`/api/jobs/${this.currentJobId}/process`, { method: 'POST' });
      const data = await res.json();

      if (data.job_status) {
        this.manifest = data;
        this.log.push({ t: new Date().toLocaleTimeString(), m: `Complete: ${data.total_ok} OK, ${data.total_err} errors in ${data.elapsed_secs}s` });
      } else {
        this.log.push({ t: new Date().toLocaleTimeString(), m: `Error: ${data.error || 'Unknown'}` });
      }
      this.processing = false;
    }
  },
  watch: {
    bookTitle() {
      if (this.currentJobId) this.createJob();
    },
    selectedRoomTone() {
      if (this.currentJobId) this.createJob();
    }
  },
  mounted() {
    this.fetchPresets();
    this.fetchRoomTone();
  }
}).mount('#app');
