(() => {
  'use strict';
  const $ = selector => document.querySelector(selector);
  const $$ = selector => Array.from(document.querySelectorAll(selector));
  const film = $('#film'), watch = $('#watch'), message = $('#media-message');
  const tabs = $$('.tabs button'), examples = $('#examples');
  const compare = $('#compare'), highlights = $('#focus-rects'), magnify = $('#magnify');
  const status = $('#case-status');
  const selectedPanel = () => document.getElementById($('.tabs [aria-selected=true]').getAttribute('aria-controls'));
  const pair = panel => Array.from(panel.querySelectorAll('video'));
  let active = null;
  const prepared = new WeakMap();

  // A simple static server may ignore byte ranges. Reuse the complete response
  // in that case so the native seek bar also works there. Never fetch on page load.
  function prepareVideo(video) {
    if (prepared.has(video)) return prepared.get(video);
    const task = (async () => {
      const source = new URL(video.src, document.baseURI);
      if (!['http:', 'https:'].includes(source.protocol) || source.origin !== location.origin) return;
      try {
        const response = await fetch(source, {headers: {Range: 'bytes=0-0'}});
        if (response.status === 200) {
          const blob = await response.blob();
          if (blob.size > 1) video.src = URL.createObjectURL(blob);
        } else {
          await response.body?.cancel();
        }
      } catch { /* The native player still has its original source. */ }
    })();
    prepared.set(video, task);
    return task;
  }

  // Direct disk files are separate origins in some browsers. Keep the page open
  // when the local video opens in a new tab, and save the displayed BibTeX verbatim.
  const directVideo = $('.watch-more a');
  if (directVideo.protocol === 'file:') {
    directVideo.removeAttribute('download');
    directVideo.target = '_blank';
    directVideo.rel = 'noopener';
    directVideo.querySelector('span').textContent = 'Open video';
    directVideo.querySelector('use').setAttribute('href','#play');
    $('.cite-tools a').href = URL.createObjectURL(new Blob([$('#citation').textContent+'\n'], {type: 'text/plain'}));
  }

  mountReels(document.querySelector('.cinema'));
  const movie = $('#movie');
  let ticket = 0;
  function closeFilm() {
    ticket += 1;
    film.pause();
    if (film.readyState) film.currentTime = 0;
    if (movie.open) movie.close();
    watch.disabled = false;
    watch.querySelector('.video-label').textContent = 'Watch video';
  }
  watch.addEventListener('click', async () => {
    resetPair();
    message.textContent = '';
    if (typeof movie.showModal !== 'function') {
      window.open(film.src, '_blank', 'noopener');
      return;
    }
    const current = ++ticket;
    movie.showModal();
    try {
      // Keep the play call within the click gesture on phones. Native range
      // playback is available on Pages. The fallback server may return a blob.
      if (location.hostname === '127.0.0.1' || location.hostname === 'localhost') await prepareVideo(film);
      if (current !== ticket || !movie.open) return;
      await film.play();
      film.focus({preventScroll:true});
    } catch (error) {
      if (current !== ticket || error.name === 'AbortError' || error.name === 'NotAllowedError') return;
      closeFilm();
      message.textContent = 'This browser could not play the video. You can download it or open the transcript below.';
    }
  });
  $('#close-movie').addEventListener('click',closeFilm);
  movie.addEventListener('click',e=>{ if (e.target === movie) closeFilm(); });
  movie.addEventListener('cancel',e=>{e.preventDefault();closeFilm();});
  film.addEventListener('ended',closeFilm);
  film.addEventListener('play',resetPair);

  // Use the original keyframes for comparison. All marks disappear during playback.
  function markState(on) {
    examples.classList.toggle('unmarked', !on);
    highlights.setAttribute('aria-pressed', String(on));
    highlights.querySelector('span').textContent = on ? 'Hide marks' : 'Show marks';
  }
  function zoomState(on) {
    examples.classList.toggle('detail', on);
    magnify.setAttribute('aria-pressed', String(on));
    magnify.querySelector('span').textContent = on ? 'Zoom out' : 'Zoom in';
  }
  for (const box of $$('.highlight')) {
    const scale = Number(box.closest('article').style.getPropertyValue('--zoom'));
    const at = (pos,size) => Math.max(0, Math.min(100, (scale*(parseFloat(pos)+parseFloat(size)/2)-50)/(scale-1)));
    box.parentElement.style.setProperty('--center', at(box.style.left,box.style.width)+'% '+at(box.style.top,box.style.height)+'%');
  }
  highlights.addEventListener('click', () => markState(highlights.getAttribute('aria-pressed') !== 'true'));
  magnify.addEventListener('click', () => zoomState(magnify.getAttribute('aria-pressed') !== 'true'));
  markState(true);

  function playbackState(playing) {
    compare.querySelector('use').setAttribute('href', playing ? '#stop' : '#play');
    compare.querySelector('span').textContent = playing ? 'Show frames' : 'Play both shots';
    highlights.disabled = magnify.disabled = playing;
  }
  function resetPair() {
    if (!active) return;
    const {panel, videos} = active;
    active = null;
    panel.classList.remove('playing');
    for (const v of videos) {
      v.pause();
      if (v.readyState) v.currentTime = 0;
    }
    playbackState(false);
    status.textContent = '';
  }
  function select(tab) {
    resetPair();
    status.textContent = '';
    zoomState(false);
    tabs.forEach(button => {
      const chosen = button === tab;
      button.setAttribute('aria-selected', String(chosen));
      button.tabIndex = chosen ? 0 : -1;
      document.getElementById(button.getAttribute('aria-controls')).hidden = !chosen;
    });
  }
  function choose(tab) {
    select(tab);
    // Keep copied links in sync without jumping the reader to a different height.
    try { history.replaceState(null, '', '#' + tab.getAttribute('aria-controls')); } catch { /* local file restrictions */ }
  }
  tabs.forEach((tab,index) => {
    tab.addEventListener('click', () => choose(tab));
    tab.addEventListener('keydown', event => {
      const dest = {ArrowLeft:(index+tabs.length-1)%tabs.length, ArrowRight:(index+1)%tabs.length,
                    Home:0, End:tabs.length-1}[event.key];
      if (dest === undefined) return;
      event.preventDefault();
      choose(tabs[dest]);
      tabs[dest].focus();
    });
  });
  // A shared case URL (including a PDF link) should open the corresponding tab.
  function activateCaseFromURL() {
    const requested = location.hash === '#wall' ? 'lamp' : location.hash.slice(1);
    const tab = tabs.find(el => el.getAttribute('aria-controls') === requested);
    if (!tab) return;
    select(tab);
    requestAnimationFrame(() => examples.scrollIntoView({block: 'start', behavior: 'instant'}));
  }
  select(tabs[0]);
  activateCaseFromURL();
  addEventListener('hashchange', activateCaseFromURL);

  compare.addEventListener('click', async () => {
    if (active) { resetPair(); return; }
    film.pause();
    const panel = selectedPanel();
    const videos = pair(panel);
    const run = active = {panel, videos};
    status.textContent = '';
    playbackState(true);
    const timer = setTimeout(() => { if (active === run) status.textContent = 'Loading both shots…'; }, 600);
    try {
      if (location.hostname === '127.0.0.1' || location.hostname === 'localhost') await Promise.all(videos.map(prepareVideo));
      if (active !== run) return;
      // Start both muted videos together after both sources are ready.
      await Promise.all(videos.map(v => { v.muted = true; return v.play(); }));
      if (active !== run) return;
      const first = Math.min(...videos.map(v => v.currentTime));
      videos.forEach(v => { if (v.currentTime - first > .1) v.currentTime = first; });
      panel.classList.add('playing');
      status.textContent = '';
    } catch {
      if (active === run) {
        resetPair();
        status.textContent = 'The clips could not play in this browser. The original comparison frames are shown above.';
      }
    } finally {
      clearTimeout(timer);
    }
  });
  for (const video of $$('.still video')) {
    video.addEventListener('ended', () => { if (active?.videos.includes(video)) resetPair(); });
  }

  const dialog = $('#figure');
  $('#zoom').addEventListener('click', event => {
    if (typeof dialog.showModal !== 'function' || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    dialog.showModal();
    dialog.querySelector('.figure-scroll').scrollTo(0,0);
  });
  dialog.querySelector('button').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });

  // Stable numeric sorting. Keep tied entries in their existing relative order.
  const body = $('#results tbody');
  const headers = $$('#results thead th');
  headers.forEach((header,index) => header.querySelector('button').addEventListener('click', () => {
    const ascending = header.hasAttribute('aria-sort') ? header.getAttribute('aria-sort') === 'descending' : index === 0;
    for (const th of headers) th.removeAttribute('aria-sort');
    header.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
    const rows = Array.from(body.rows);
    rows.sort((a,b) => {
      const x = a.cells[index].textContent, y = b.cells[index].textContent;
      return (index ? Number(x)-Number(y) : x.localeCompare(y,'en')) * (ascending ? 1 : -1);
    });
    body.append(...rows);
  }));

  const copy = $('#copy-citation');
  let feedback;
  copy.addEventListener('click', async () => {
    const citation = $('#citation');
    let copied = false;
    try {
      await navigator.clipboard.writeText(citation.textContent);
      copied = true;
    } catch {
      const selection = window.getSelection(), range = document.createRange();
      range.selectNodeContents(citation);
      selection.removeAllRanges();
      selection.addRange(range);
      try { copied = document.execCommand('copy'); } catch { /* text stays selected */ }
      if (copied) selection.removeAllRanges();
    }
    clearTimeout(feedback);
    copy.querySelector('span').textContent = copied ? 'Copied' : 'Selected';
    $('#copy-status').textContent = copied ? 'Citation copied.' : 'Citation selected. Use your browser’s Copy command or download the .bib file.';
    feedback = setTimeout(() => {
      copy.querySelector('span').textContent = 'Copy';
      $('#copy-status').textContent = '';
    }, 3200);
  });
  document.documentElement.classList.remove('no-js');
})();
