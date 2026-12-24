"use strict";

// Share time and raw channel only when the server matched the complete source scene.
function setupMuscleViz(config) {
  if (!config.muscleViz) return;
  const button = get("muscleViz"), dialog = get("muscleDialog"), panel = get("musclePanel");
  const liveLink = location.hash === "#muscle-live";
  let loaded = false, linked = false, first = liveLink || location.hash === "#muscle";
  const send = payload => panel.contentWindow.postMessage(payload,location.origin);
  function sync() {
    if (!loaded || !linked || !dialog.open) return;
    send({type:"muscle-seek",time:Number(get("seek").value),
      channel:get("channel").selectedOptions[0]?.textContent});
  }
  function open() {
    linked = config.muscleLinked && ready && mode === "playback" && get("clip").value === "full";
    window.poseRenderer.pause();
    dialog.showModal();
    const live = mode === "stream" || liveLink;
    if (!panel.hasAttribute("src")) panel.src = "/muscle"+(live?"#live":"");
    else {
      send({type:"muscle-open",live});
      if (!live) sync();
    }
  }
  button.hidden = false;
  button.onclick = open;
  dialog.onclose = () => { if (loaded) send({type:"muscle-pause"}); };
  window.addEventListener("message", event => {
    if (event.origin !== location.origin || event.source !== panel.contentWindow) return;
    const info = event.data;
    if (info?.type === "muscle-ready") { loaded = true; if (!first) sync(); first = false; }
    if (info?.type !== "muscle-close" || !dialog.open) return;
    if (linked && Number.isFinite(info.time)) {
      const seek = get("seek"), channel = get("channel");
      seek.value = info.time;
      seek.dispatchEvent(new Event("input"));
      const index = [...channel.options].findIndex(row => row.textContent === info.channel);
      if (index >= 0) {
        channel.selectedIndex = index;
        channel.dispatchEvent(new Event("change"));
      }
    }
    dialog.close();
  });
  // A direct link opens on a valid sample even if the full clip starts with a gap.
  if (first) open();
}
