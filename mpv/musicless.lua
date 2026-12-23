-- musicless.lua — MPV module for live & background music removal (spleeter, uvr, tiger)
-- Integrates with uosc (checkbox, progress badge, save button, menus) and falls back to mp.input / OSD.

local mp = require("mp")
local msg = require("mp.msg")
local utils = require("mp.utils")
local options = require("mp.options")

local has_input, mp_input = pcall(require, "mp.input")
local SCRIPT_NAME = mp.get_script_name()

local function resolve_bin(val, fallback)
    if not val or val == "" or val:sub(1, 1) == "@" then
        return fallback
    end
    return val
end

local opts = {
    musicless_bin = "@musicless_bin@",
    ffmpeg_bin = "@ffmpeg_bin@",
    pw_cli_bin = "@pw_cli_bin@",
    pactl_bin = "@pactl_bin@",
    model = "spleeter",
    uvr_model = "UVR_MDXNET_9482.onnx",
    live_threads = 4,
    bg_threads = 4,
    sync_offset_pipewire = 0.18,
    sync_offset_pulse = 0.22,
    cache_dir = "",
}
options.read_options(opts, "musicless")

opts.musicless_bin = resolve_bin(opts.musicless_bin, "musicless")
opts.ffmpeg_bin = resolve_bin(opts.ffmpeg_bin, "ffmpeg")
opts.pw_cli_bin = resolve_bin(opts.pw_cli_bin, "pw-cli")
opts.pactl_bin = resolve_bin(opts.pactl_bin, "pactl")

local MODELS = {
    { id = "spleeter", label = "Spleeter",    badge = "SP", hint = "Fast (2.2s live, clearest speech)" },
    { id = "uvr",      label = "UVR MDX-Net", badge = "UV", hint = "Cleaner separation (5.2s live)" },
    { id = "tiger",    label = "TIGER-DnR",   badge = "TG", hint = "Dialogue + SFX (full-video only)" },
}

local function model_info(id)
    for _, m in ipairs(MODELS) do
        if m.id == id then return m end
    end
    return MODELS[1]
end

local MPV_PID = utils.getpid()
local HOME = os.getenv("HOME") or "/tmp"
local XDG_CACHE = os.getenv("XDG_CACHE_HOME") or (HOME .. "/.cache")
local CACHE_DIR = (opts.cache_dir ~= "" and opts.cache_dir) or (XDG_CACHE .. "/musicless/mpv")
local RUNTIME_DIR = "/tmp/musicless-mpv-" .. tostring(MPV_PID)

local state = {
    uosc_available = false,
    model = opts.model,

    live_checked = false,
    live_loading = false,
    live_routed = false,
    live_backend = nil,
    live_model = nil,
    live_delay = 2.2,
    live_sync_offset = 0.18,
    sink_name = nil,
    pw_node_id = nil,
    pa_mod_id = nil,
    pipe_cmd = nil,
    pipe_pid = nil,
    pipe_pidfile = RUNTIME_DIR .. "/pipe.pid",
    pause_file = RUNTIME_DIR .. "/pause.flag",
    pipe_ready_timer = nil,
    pipe_ready_tries = 0,
    orig_audio_device = nil,

    media_path = nil,
    media_is_local = false,
    orig_aid = nil,
    clean_aid = nil,
    clean_is_partial = false,
    loaded_partial_done_s = 0,

    bg_running = false,
    bg_cmd = nil,
    bg_model = nil,
    bg_pct = 0,
    bg_done_s = 0,
    bg_total_s = 0,
    bg_partial_m3u8 = "",
    bg_progress_file = RUNTIME_DIR .. "/progress.json",
    bg_hls_dir = RUNTIME_DIR .. "/hls",
    bg_out_path = nil,
    bg_timer = nil,

    ready_audio_path = nil,
    ready_model = nil,
    saving = false,
}

-- ---------- Helpers ----------

local function run_sync(args)
    return mp.command_native({
        name = "subprocess",
        args = args,
        capture_stdout = true,
        capture_stderr = true,
        playback_only = false,
    })
end

local function mkdir_p(dir)
    run_sync({ "mkdir", "-p", dir })
end

local function file_exists(path)
    if not path or path == "" then return false end
    local info = utils.file_info(path)
    return info ~= nil and info.is_file
end

local function read_file(path)
    local f = io.open(path, "r")
    if not f then return nil end
    local data = f:read("*a")
    f:close()
    return data
end

local function write_file(path, text)
    local f = io.open(path, "w")
    if not f then return false end
    f:write(text or "")
    f:close()
    return true
end

local function djb2_hash(s)
    local h = 5381
    for i = 1, #s do
        h = ((h * 33) + s:byte(i)) % 4294967296
    end
    return string.format("%08x", h)
end

local function format_time(sec)
    sec = math.max(0, math.floor(sec or 0))
    local h = math.floor(sec / 3600)
    local m = math.floor((sec % 3600) / 60)
    local s = sec % 60
    if h > 0 then
        return string.format("%d:%02d:%02d", h, m, s)
    end
    return string.format("%02d:%02d", m, s)
end

local function split_path(path)
    local dir, file = utils.split_path(path)
    local stem, ext = file:match("^(.*)%.([^%.]+)$")
    if not stem then
        stem, ext = file, "mkv"
    end
    return dir, stem, ext
end

local function resolve_local_path(path)
    if not path or path == "" then return nil, false end
    if path:match("^[%a][%w%+%-%.]*://") then return path, false end
    local abs = path
    if abs:sub(1, 1) ~= "/" then
        local wd = mp.get_property("working-directory") or ""
        abs = utils.join_path(wd, path)
    end
    return abs, file_exists(abs)
end

local function cache_audio_path(media_path, model)
    local info = utils.file_info(media_path)
    if not info then return nil end
    local key = string.format("%s|%s|%s|%s", media_path, tostring(info.size), tostring(info.mtime), model)
    return CACHE_DIR .. "/" .. djb2_hash(key) .. "-" .. model .. ".m4a"
end

local function osd(text, dur)
    mp.osd_message("[musicless] " .. text, dur or 2.5)
end

local function script_cmd(action)
    return "script-message-to " .. SCRIPT_NAME .. " " .. action
end

-- ---------- uosc UI ----------

local function uosc_set_button(name, props)
    if not state.uosc_available then return end
    mp.commandv("script-message-to", "uosc", "set-button", name, utils.format_json(props))
end

local function update_ui()
    local mi = model_info(state.model)

    -- 1. Live Remove Music Checkbox
    local live_icon = "check_box_outline_blank"
    local live_active = false
    local live_badge = nil
    local live_tip = string.format("Live Remove Music [%s] (Off)", mi.label)

    if state.live_loading then
        live_icon = "hourglass_top"
        live_active = true
        live_badge = "..."
        live_tip = string.format("Loading live %s model...", state.live_model or mi.label)
    elseif state.live_checked then
        live_icon = "check_box"
        live_active = true
        if state.clean_aid and not state.clean_is_partial then
            live_tip = string.format("Music Removed [%s] (Full track, 0ms delay)", model_info(state.ready_model or state.model).label)
        elseif state.clean_aid and state.clean_is_partial then
            live_tip = string.format("Music Removed [%s] (Seek-ready segment, 0ms delay)", model_info(state.bg_model or state.model).label)
        else
            live_tip = string.format("Live Remove Music [%s] (On)", model_info(state.live_model or state.model).label)
        end
    end

    uosc_set_button("musicless-live", {
        icon = live_icon,
        active = live_active,
        badge = live_badge,
        tooltip = live_tip,
        command = script_cmd("toggle-live"),
    })

    -- 2. Background Full-Video Process Button
    local proc_icon = "auto_fix_high"
    local proc_active = false
    local proc_badge = nil
    local proc_tip = string.format("Remove Music From Full Video [%s] (seek-ready & saveable)", mi.label)

    if state.bg_running then
        proc_icon = "hourglass_top"
        proc_active = true
        proc_badge = tostring(state.bg_pct) .. "%"
        if state.bg_total_s > 0 then
            proc_tip = string.format(
                "Removing music [%s]: %d%% (%s / %s) — Click to cancel",
                model_info(state.bg_model).label,
                state.bg_pct,
                format_time(state.bg_done_s),
                format_time(state.bg_total_s)
            )
        else
            proc_tip = string.format("Loading %s model...", model_info(state.bg_model).label)
        end
    elseif state.ready_audio_path and state.ready_model == state.model then
        proc_icon = "check_circle"
        proc_active = true
        proc_badge = "100%"
        proc_tip = string.format("Full video ready [%s] — Click to toggle", mi.label)
    end

    uosc_set_button("musicless-process", {
        icon = proc_icon,
        active = proc_active,
        badge = proc_badge,
        tooltip = proc_tip,
        hide = not state.media_is_local,
        command = script_cmd("toggle-process"),
    })

    -- 3. Save Button (shown only when full video separation is complete)
    local can_save = state.media_is_local and (state.ready_audio_path ~= nil) and file_exists(state.ready_audio_path)
    uosc_set_button("musicless-save", {
        icon = state.saving and "hourglass_top" or "save",
        active = state.saving,
        tooltip = state.saving and "Saving musicless video..." or "Save Musicless Video",
        hide = not can_save,
        command = script_cmd("open-save-menu"),
    })

    -- 4. Model Picker & Menu Button
    uosc_set_button("musicless-model", {
        icon = "tune",
        badge = mi.badge,
        tooltip = string.format("Musicless Model: %s — Click to switch", mi.label),
        command = script_cmd("open-menu"),
    })
end

-- ---------- Audio track switching ----------

local function current_audio_tracks()
    local tracks = mp.get_property_native("track-list") or {}
    local res = {}
    for _, t in ipairs(tracks) do
        if t.type == "audio" then
            table.insert(res, t)
        end
    end
    return res
end

local function remember_orig_aid()
    if state.orig_aid ~= nil then return end
    local aid = mp.get_property_number("aid")
    if aid and aid ~= state.clean_aid then
        state.orig_aid = aid
    else
        for _, t in ipairs(current_audio_tracks()) do
            if not t.external then
                state.orig_aid = t.id
                break
            end
        end
    end
end

local function detach_clean_track(restore_orig)
    local old_id = state.clean_aid
    state.clean_aid = nil
    state.clean_is_partial = false
    state.loaded_partial_done_s = 0
    if restore_orig and state.orig_aid then
        mp.set_property_number("aid", state.orig_aid)
    end
    if old_id then
        pcall(mp.commandv, "audio-remove", tostring(old_id))
    end
end

local function attach_clean_track(path, is_partial, done_s)
    remember_orig_aid()
    local old_id = state.clean_aid
    local before = {}
    for _, t in ipairs(current_audio_tracks()) do
        before[t.id] = true
    end

    local title = is_partial
        and string.format("Musicless (%s - partial)", state.bg_model or state.model)
        or string.format("Musicless (%s)", state.ready_model or state.model)

    mp.commandv("audio-add", path, "select", title)

    local new_id = nil
    for _, t in ipairs(current_audio_tracks()) do
        if not before[t.id] then
            new_id = t.id
            break
        end
    end
    if not new_id then
        new_id = mp.get_property_number("aid")
    end

    state.clean_aid = new_id
    state.clean_is_partial = is_partial
    state.loaded_partial_done_s = done_s or 0

    if old_id and old_id ~= new_id then
        pcall(mp.commandv, "audio-remove", tostring(old_id))
    end
end

-- ---------- Live PipeWire / PulseAudio pipe ----------

local function set_pipe_paused(paused)
    if not state.pipe_cmd then return end
    if paused then
        write_file(state.pause_file, "1")
    else
        os.remove(state.pause_file)
    end
end

local function signal_pipe_flush()
    if not state.pipe_pid then return end
    mp.command_native_async({
        name = "subprocess",
        args = { "kill", "-USR1", tostring(state.pipe_pid) },
        playback_only = false,
    }, function() end)
end

local function unroute_live_audio()
    if not state.live_routed then return end
    state.live_routed = false
    if state.orig_audio_device then
        mp.set_property("audio-device", state.orig_audio_device)
    else
        mp.set_property("audio-device", "auto")
    end
    mp.set_property_number("audio-delay", 0)
    set_pipe_paused(true)
end

local function find_sink_device_name(sink_name)
    local devs = mp.get_property_native("audio-device-list") or {}
    for _, d in ipairs(devs) do
        if d.name and d.name:find(sink_name, 1, true) then
            return d.name
        end
    end
    return nil
end

local function route_live_audio()
    if not state.sink_name or not state.pipe_pid then return false end
    local dev = find_sink_device_name(state.sink_name)
    if not dev then
        local ao = mp.get_property("current-ao") or state.live_backend or "pipewire"
        dev = ao .. "/" .. state.sink_name
    end
    if not state.orig_audio_device then
        state.orig_audio_device = mp.get_property("audio-device") or "auto"
    end
    set_pipe_paused(mp.get_property_bool("pause", false))
    mp.set_property("audio-device", dev)
    mp.set_property_number("audio-delay", -(state.live_delay + state.live_sync_offset))
    state.live_routed = true
    signal_pipe_flush()
    return true
end

local function stop_live_pipe()
    if state.pipe_ready_timer then
        state.pipe_ready_timer:kill()
        state.pipe_ready_timer = nil
    end
    unroute_live_audio()
    state.live_loading = false

    if state.pipe_cmd then
        pcall(mp.abort_async_command, state.pipe_cmd)
        state.pipe_cmd = nil
    end
    if state.pipe_pid then
        run_sync({ "kill", "-TERM", tostring(state.pipe_pid) })
        state.pipe_pid = nil
    end
    if state.pw_node_id then
        run_sync({ opts.pw_cli_bin, "destroy", tostring(state.pw_node_id) })
        state.pw_node_id = nil
    end
    if state.pa_mod_id then
        run_sync({ opts.pactl_bin, "unload-module", tostring(state.pa_mod_id) })
        state.pa_mod_id = nil
    end

    os.remove(state.pipe_pidfile)
    os.remove(state.pause_file)
    state.sink_name = nil
    state.live_backend = nil
    state.live_model = nil
    state.orig_audio_device = nil
end

local function create_null_sink(sink_name)
    local pw = run_sync({ opts.pw_cli_bin, "info", "0" })
    if pw.status == 0 then
        local spec = string.format(
            "{ factory.name=support.null-audio-sink node.name=%s node.description=Musicless_MPV media.class=Audio/Sink object.linger=true session.suspend-timeout-seconds=0 node.always-process=true audio.position=[FL FR] }",
            sink_name
        )
        local res = run_sync({ opts.pw_cli_bin, "create-node", "adapter", spec })
        if res.status == 0 and res.stdout then
            local id = res.stdout:match("id%s+(%d+)")
            if id then
                return "pipewire", id, nil
            end
        end
    end

    local pa = run_sync({
        opts.pactl_bin, "load-module", "module-null-sink",
        "sink_name=" .. sink_name,
        "sink_properties=device.description=Musicless_MPV",
    })
    if pa.status == 0 and pa.stdout then
        local id = pa.stdout:match("(%d+)")
        if id then
            return "pulse", nil, id
        end
    end

    return nil, nil, nil
end

local function apply_best_source_for_position()
    if not state.live_checked then return end

    -- 1. Full 100% processed audio ready -> 0ms delay, shut down live pipe
    if state.ready_audio_path and state.ready_model == state.model and file_exists(state.ready_audio_path) then
        if state.live_routed or state.pipe_cmd then
            stop_live_pipe()
        end
        if not state.clean_aid or state.clean_is_partial then
            attach_clean_track(state.ready_audio_path, false, 0)
        else
            mp.set_property_number("aid", state.clean_aid)
        end
        update_ui()
        return
    end

    -- 2. Partial pre-processed HLS already covers this timestamp (6s safety margin)
    local pos = mp.get_property_number("time-pos") or 0
    if state.bg_running and state.bg_partial_m3u8 ~= "" and file_exists(state.bg_partial_m3u8) and pos < (state.bg_done_s - 6) then
        if state.live_routed then
            unroute_live_audio()
        end
        if (not state.clean_aid) or (not state.clean_is_partial) or (pos >= state.loaded_partial_done_s - 4) then
            attach_clean_track(state.bg_partial_m3u8, true, state.bg_done_s)
        else
            mp.set_property_number("aid", state.clean_aid)
        end
        update_ui()
        return
    end

    -- 3. Unprocessed region -> live pipe
    if state.clean_aid then
        detach_clean_track(true)
    end
    if state.pipe_pid and not state.live_routed then
        route_live_audio()
    end
    update_ui()
end

local function start_live_pipe()
    stop_live_pipe()
    mkdir_p(RUNTIME_DIR)

    local live_model = state.model
    if live_model == "tiger" then
        live_model = "spleeter"
        osd("TIGER is offline-only (~4x RTF) — using Spleeter live; click Process for TIGER", 4)
    end

    local sink_name = "musicless_mpv_" .. tostring(MPV_PID)
    local backend, pw_id, pa_id = create_null_sink(sink_name)
    if not backend then
        osd("Failed to create PipeWire/PulseAudio null sink", 4)
        state.live_checked = false
        update_ui()
        return
    end

    state.sink_name = sink_name
    state.live_backend = backend
    state.pw_node_id = pw_id
    state.pa_mod_id = pa_id
    state.live_model = live_model
    state.live_delay = (live_model == "uvr") and 5.2 or 2.2
    state.live_sync_offset = (backend == "pipewire") and opts.sync_offset_pipewire or opts.sync_offset_pulse
    state.live_loading = true

    os.remove(state.pipe_pidfile)
    os.remove(state.pause_file)
    update_ui()
    osd(string.format("Loading live %s...", model_info(live_model).label), 2)

    local args = {
        opts.musicless_bin,
        "--pipe",
        "--model", live_model,
        "--uvr-model", opts.uvr_model,
        "--backend", backend,
        "--sink", sink_name,
        "--threads", tostring(opts.live_threads),
        "--delay", string.format("%.2f", state.live_delay),
        "--pause-file", state.pause_file,
        "--pidfile", state.pipe_pidfile,
    }

    state.pipe_cmd = mp.command_native_async({
        name = "subprocess",
        args = args,
        capture_stderr = true,
        playback_only = false,
    }, function(success, res, err)
        if state.pipe_cmd == nil then return end
        msg.warn("musicless --pipe exited: " .. tostring(err or (res and res.stderr) or "unknown"))
        stop_live_pipe()
        if state.live_checked and not (state.ready_audio_path and state.ready_model == state.model) then
            state.live_checked = false
            osd("Live pipe stopped unexpectedly", 3)
        end
        update_ui()
    end)

    state.pipe_ready_tries = 0
    state.pipe_ready_timer = mp.add_periodic_timer(0.15, function()
        state.pipe_ready_tries = state.pipe_ready_tries + 1
        local pid_txt = read_file(state.pipe_pidfile)
        local pid = pid_txt and tonumber(pid_txt:match("%d+"))
        local dev = find_sink_device_name(sink_name)

        if pid and (dev or state.pipe_ready_tries >= 15) then
            state.pipe_pid = pid
            state.live_loading = false
            if state.pipe_ready_timer then
                state.pipe_ready_timer:kill()
                state.pipe_ready_timer = nil
            end
            apply_best_source_for_position()
            osd(string.format("Live music removal ON [%s]", model_info(live_model).label), 2)
        elseif state.pipe_ready_tries > 120 then
            stop_live_pipe()
            state.live_checked = false
            osd("Timed out waiting for musicless --pipe", 4)
            update_ui()
        end
    end)
end

local function set_live_checked(enable)
    state.live_checked = enable
    if not enable then
        stop_live_pipe()
        detach_clean_track(true)
        osd("Musicless OFF", 2)
        update_ui()
        return
    end

    if state.ready_audio_path and state.ready_model == state.model and file_exists(state.ready_audio_path) then
        attach_clean_track(state.ready_audio_path, false, 0)
        osd(string.format("Musicless ON [%s — full track]", model_info(state.model).label), 2)
        update_ui()
        return
    end

    start_live_pipe()
end

-- ---------- Background full-video processing ----------

local function stop_bg_process(silent)
    if state.bg_timer then
        state.bg_timer:kill()
        state.bg_timer = nil
    end
    if state.bg_cmd then
        pcall(mp.abort_async_command, state.bg_cmd)
        state.bg_cmd = nil
    end
    if state.clean_is_partial then
        detach_clean_track(true)
        if state.live_checked and state.pipe_pid then
            route_live_audio()
        end
    end
    state.bg_running = false
    state.bg_pct = 0
    state.bg_done_s = 0
    state.bg_total_s = 0
    state.bg_partial_m3u8 = ""
    os.remove(state.bg_progress_file)
    if not silent then
        osd("Cancelled full-video processing", 2)
    end
    update_ui()
end

local function poll_bg_progress()
    if not state.bg_running then return end
    local raw = read_file(state.bg_progress_file)
    if not raw or raw == "" then return end
    local data = utils.parse_json(raw)
    if not data then return end

    state.bg_pct = tonumber(data.pct) or state.bg_pct
    state.bg_done_s = tonumber(data.done_s) or state.bg_done_s
    state.bg_total_s = tonumber(data.total_s) or state.bg_total_s
    if data.partial_m3u8 and data.partial_m3u8 ~= "" then
        state.bg_partial_m3u8 = data.partial_m3u8
    end

    if state.live_checked and state.clean_aid and state.clean_is_partial then
        local pos = mp.get_property_number("time-pos") or 0
        if pos >= (state.loaded_partial_done_s - 4) then
            if state.bg_done_s >= (state.loaded_partial_done_s + 5) and file_exists(state.bg_partial_m3u8) then
                attach_clean_track(state.bg_partial_m3u8, true, state.bg_done_s)
            else
                apply_best_source_for_position()
            end
        end
    end

    update_ui()
end

local function start_bg_process()
    if not state.media_is_local or not state.media_path then
        osd("Full-video processing requires a local video file", 3)
        return
    end

    local out_path = cache_audio_path(state.media_path, state.model)
    if out_path and file_exists(out_path) then
        state.ready_audio_path = out_path
        state.ready_model = state.model
        state.live_checked = true
        apply_best_source_for_position()
        osd(string.format("Loaded cached %s track — Save button ready", model_info(state.model).label), 3)
        return
    end

    stop_bg_process(true)
    mkdir_p(CACHE_DIR)
    mkdir_p(RUNTIME_DIR)
    run_sync({ "rm", "-rf", state.bg_hls_dir })
    mkdir_p(state.bg_hls_dir)
    os.remove(state.bg_progress_file)

    remember_orig_aid()
    local audio_stream_idx = 0
    if state.orig_aid then
        local idx = 0
        for _, t in ipairs(current_audio_tracks()) do
            if not t.external then
                if t.id == state.orig_aid then
                    audio_stream_idx = idx
                    break
                end
                idx = idx + 1
            end
        end
    end

    local target_model = state.model
    local target_media = state.media_path
    state.bg_running = true
    state.bg_model = target_model
    state.bg_out_path = out_path
    state.bg_pct = 0
    state.bg_done_s = 0
    state.bg_total_s = mp.get_property_number("duration") or 0
    state.bg_partial_m3u8 = ""

    local args = {
        opts.musicless_bin,
        "--extract-audio", target_media,
        "--extract-out", out_path,
        "--model", target_model,
        "--uvr-model", opts.uvr_model,
        "--threads", tostring(opts.bg_threads),
        "--audio-stream", tostring(audio_stream_idx),
        "--hls-dir", state.bg_hls_dir,
        "--progress-file", state.bg_progress_file,
    }

    osd(string.format("Processing full video [%s] in background...", model_info(target_model).label), 3)
    update_ui()

    state.bg_timer = mp.add_periodic_timer(0.5, poll_bg_progress)
    state.bg_cmd = mp.command_native_async({
        name = "subprocess",
        args = args,
        capture_stderr = true,
        playback_only = false,
    }, function(success, res, err)
        if state.bg_timer then
            state.bg_timer:kill()
            state.bg_timer = nil
        end
        local was_running = state.bg_running
        state.bg_running = false
        state.bg_cmd = nil

        if not was_running or state.media_path ~= target_media then
            update_ui()
            return
        end

        if success and res and res.status == 0 and file_exists(out_path) then
            state.ready_audio_path = out_path
            state.ready_model = target_model
            state.bg_pct = 100
            state.live_checked = true
            apply_best_source_for_position()
            osd(string.format("Full video ready [%s] — Save button unlocked", model_info(target_model).label), 4)
        else
            local err_msg = (res and res.stderr and res.stderr:match("([^\n]+)%s*$")) or tostring(err or "failed")
            msg.error("musicless --extract-audio error: " .. tostring(res and res.stderr or err))
            osd("Processing failed: " .. err_msg, 5)
        end
        update_ui()
    end)
end

-- ---------- Saving / replacing video (only musicless audio) ----------

local function remux_video(dest_path, replace_original)
    if state.saving then return end
    if not state.media_is_local or not state.media_path or not state.ready_audio_path or not file_exists(state.ready_audio_path) then
        osd("Full musicless audio is not ready yet", 3)
        return
    end

    local orig_path = state.media_path
    local dir, stem, ext = split_path(replace_original and orig_path or dest_path)
    local tmp_out = dir .. "." .. stem .. ".musicless.tmp." .. ext
    local ext_low = ext:lower()

    local args = {
        opts.ffmpeg_bin, "-v", "error", "-nostdin", "-y",
        "-i", orig_path,
        "-i", state.ready_audio_path,
        "-map", "0:v?",
        "-map", "1:a:0",
        "-map", "0:s?",
        "-map", "0:d?",
        "-c:v", "copy",
        "-c:s", "copy",
        "-disposition:a:0", "default",
    }

    if ext_low == "webm" then
        table.insert(args, "-c:a")
        table.insert(args, "libopus")
        table.insert(args, "-b:a")
        table.insert(args, "160k")
    else
        table.insert(args, "-c:a")
        table.insert(args, "copy")
    end

    if ext_low == "mp4" or ext_low == "m4v" or ext_low == "mov" then
        table.insert(args, "-movflags")
        table.insert(args, "+faststart")
    end

    table.insert(args, tmp_out)

    state.saving = true
    update_ui()
    osd(replace_original and "Replacing original video..." or ("Saving to " .. dest_path .. "..."), 3)

    mp.command_native_async({
        name = "subprocess",
        args = args,
        capture_stderr = true,
        playback_only = false,
    }, function(success, res, err)
        state.saving = false
        local info = utils.file_info(tmp_out)
        if not (success and res and res.status == 0 and info and info.size and info.size > 0) then
            os.remove(tmp_out)
            local detail = (res and res.stderr and res.stderr:match("([^\n]+)%s*$")) or tostring(err or "ffmpeg error")
            osd("Save failed: " .. detail, 5)
            update_ui()
            return
        end

        local final_path = replace_original and orig_path or dest_path
        local ok, ren_err = os.rename(tmp_out, final_path)
        if not ok then
            local mv = run_sync({ "mv", "-f", tmp_out, final_path })
            if mv.status ~= 0 then
                os.remove(tmp_out)
                osd("Save rename failed: " .. tostring(ren_err or mv.stderr), 5)
                update_ui()
                return
            end
        end

        if replace_original then
            local pos = mp.get_property_number("time-pos") or 0
            os.remove(state.ready_audio_path)
            state.ready_audio_path = nil
            state.ready_model = nil
            state.live_checked = false
            detach_clean_track(false)
            osd("Original video replaced! Reloading...", 3)
            mp.commandv("loadfile", orig_path, "replace", string.format("start=%.3f", pos))
        else
            osd("Saved musicless video: " .. final_path, 4)
        end
        update_ui()
    end)
end

local function prompt_custom_save_path()
    if not state.media_path then return end
    local dir, stem, ext = split_path(state.media_path)
    local default_path = dir .. stem .. ".musicless." .. ext
    if has_input then
        mp_input.get({
            prompt = "Save musicless video to: ",
            default_text = default_path,
            cursor_position = #default_path + 1,
            submit = function(text)
                mp_input.terminate()
                if text and text ~= "" then
                    remux_video(text, false)
                end
            end,
        })
    else
        remux_video(default_path, false)
    end
end

-- ---------- Menus (uosc + mp.input fallback) ----------

local function open_menu_generic(id, title, items)
    if state.uosc_available then
        mp.commandv("script-message-to", "uosc", "open-menu", utils.format_json({
            type = id,
            title = title,
            items = items,
        }))
        return
    end
    if has_input then
        local labels = {}
        for _, it in ipairs(items) do
            table.insert(labels, it.title .. (it.hint and ("  [" .. it.hint .. "]") or ""))
        end
        mp_input.select({
            prompt = title .. ": ",
            items = labels,
            submit = function(idx)
                local chosen = items[idx]
                if chosen and chosen.value then
                    mp.command(chosen.value)
                end
            end,
        })
    end
end

local function open_replace_confirm_menu()
    if not state.media_path then return end
    local _, stem, ext = split_path(state.media_path)
    open_menu_generic("musicless-confirm-replace", "Replace Original File?", {
        {
            title = "Confirm: Overwrite " .. stem .. "." .. ext,
            hint = "Musicless audio only",
            icon = "warning",
            value = script_cmd("do-save-replace"),
        },
        {
            title = "Cancel",
            icon = "close",
            value = "ignore",
        },
    })
end

local function open_save_menu()
    if not state.media_path or not state.ready_audio_path then
        osd("Finish processing the full video first to save", 3)
        return
    end
    local dir, stem, ext = split_path(state.media_path)
    local default_name = stem .. ".musicless." .. ext
    open_menu_generic("musicless-save-menu", "Save Musicless Video", {
        {
            title = "Save as new file",
            hint = default_name,
            icon = "save",
            value = script_cmd("do-save-new"),
        },
        {
            title = "Save to custom path...",
            hint = dir,
            icon = "drive_file_rename_outline",
            value = script_cmd("do-save-custom"),
        },
        {
            title = "Replace original file",
            hint = stem .. "." .. ext,
            icon = "published_with_changes",
            value = script_cmd("confirm-replace"),
        },
    })
end

local function open_main_menu()
    local items = {}
    for _, m in ipairs(MODELS) do
        table.insert(items, {
            title = "Model: " .. m.label,
            hint = m.hint,
            active = (state.model == m.id),
            icon = (state.model == m.id) and "radio_button_checked" or "radio_button_unchecked",
            value = script_cmd("set-model " .. m.id),
        })
    end
    table.insert(items, {
        title = state.live_checked and "Live Remove Music: ON" or "Live Remove Music: OFF",
        hint = "Checkbox (m)",
        active = state.live_checked,
        icon = state.live_checked and "check_box" or "check_box_outline_blank",
        value = script_cmd("toggle-live"),
    })
    if state.media_is_local then
        table.insert(items, {
            title = state.bg_running and ("Cancel Full-Video Processing (" .. state.bg_pct .. "%)") or "Process Full Video",
            hint = model_info(state.model).label .. " (Shift+M)",
            active = state.bg_running,
            icon = state.bg_running and "cancel" or "auto_fix_high",
            value = script_cmd("toggle-process"),
        })
        if state.ready_audio_path and file_exists(state.ready_audio_path) then
            table.insert(items, {
                title = "Save Musicless Video...",
                hint = "New file or replace original (Ctrl+s)",
                icon = "save",
                value = script_cmd("open-save-menu"),
            })
        end
    end
    open_menu_generic("musicless-menu", "Musicless", items)
end

-- ---------- Model switching ----------

local function set_model(new_model)
    if new_model ~= "spleeter" and new_model ~= "uvr" and new_model ~= "tiger" then return end
    if state.model == new_model then return end
    state.model = new_model

    if state.bg_running then
        stop_bg_process(true)
    end

    state.ready_audio_path = nil
    state.ready_model = nil
    if state.media_is_local and state.media_path then
        local cached = cache_audio_path(state.media_path, new_model)
        if cached and file_exists(cached) then
            state.ready_audio_path = cached
            state.ready_model = new_model
        end
    end

    if state.live_checked then
        if state.ready_audio_path then
            apply_best_source_for_position()
        else
            detach_clean_track(true)
            start_live_pipe()
        end
    end

    osd("Model: " .. model_info(new_model).label, 2)
    update_ui()
end

-- ---------- MPV hooks ----------

mp.register_script_message("uosc-version", function()
    state.uosc_available = true
    update_ui()
end)

mp.register_script_message("toggle-live", function()
    set_live_checked(not state.live_checked)
end)

mp.register_script_message("toggle-process", function()
    if state.bg_running then
        stop_bg_process(false)
    elseif state.ready_audio_path and state.ready_model == state.model and file_exists(state.ready_audio_path) then
        set_live_checked(not state.live_checked)
    else
        start_bg_process()
    end
end)

mp.register_script_message("set-model", set_model)
mp.register_script_message("open-menu", open_main_menu)
mp.register_script_message("open-save-menu", open_save_menu)
mp.register_script_message("confirm-replace", open_replace_confirm_menu)

mp.register_script_message("do-save-new", function()
    if not state.media_path then return end
    local dir, stem, ext = split_path(state.media_path)
    remux_video(dir .. stem .. ".musicless." .. ext, false)
end)

mp.register_script_message("do-save-custom", prompt_custom_save_path)

mp.register_script_message("do-save-replace", function()
    if not state.media_path then return end
    remux_video(state.media_path, true)
end)

mp.observe_property("pause", "bool", function(_, val)
    if state.live_routed then
        set_pipe_paused(val == true)
    end
end)

mp.register_event("file-loaded", function()
    stop_bg_process(true)
    state.clean_aid = nil
    state.clean_is_partial = false
    state.loaded_partial_done_s = 0
    state.orig_aid = nil
    state.ready_audio_path = nil
    state.ready_model = nil

    local raw_path = mp.get_property("path")
    local abs_path, is_local = resolve_local_path(raw_path)
    state.media_path = abs_path
    state.media_is_local = is_local
    remember_orig_aid()

    if state.media_is_local and abs_path then
        local cached = cache_audio_path(abs_path, state.model)
        if cached and file_exists(cached) then
            state.ready_audio_path = cached
            state.ready_model = state.model
        end
    end

    if state.live_checked then
        if state.ready_audio_path then
            apply_best_source_for_position()
        elseif state.pipe_pid then
            route_live_audio()
            signal_pipe_flush()
        else
            start_live_pipe()
        end
    end
    update_ui()
end)

mp.register_event("seek", function()
    if state.live_checked then
        if state.live_routed then
            signal_pipe_flush()
        end
        apply_best_source_for_position()
    end
end)

mp.register_event("playback-restart", function()
    if state.live_checked then
        if state.live_routed then
            set_pipe_paused(mp.get_property_bool("pause", false))
            signal_pipe_flush()
        end
        apply_best_source_for_position()
    end
end)

mp.register_event("end-file", function()
    if state.live_routed then
        signal_pipe_flush()
    end
end)

mp.register_event("shutdown", function()
    stop_bg_process(true)
    stop_live_pipe()
    run_sync({ "rm", "-rf", RUNTIME_DIR })
end)

mp.add_key_binding("m", "musicless-toggle-live", function()
    set_live_checked(not state.live_checked)
end)
mp.add_key_binding("M", "musicless-toggle-process", function()
    if state.bg_running then
        stop_bg_process(false)
    else
        start_bg_process()
    end
end)
mp.add_key_binding("Alt+m", "musicless-menu", open_main_menu)
mp.add_key_binding("Ctrl+s", "musicless-save", open_save_menu)

mp.commandv("script-message-to", "uosc", "get-version", SCRIPT_NAME)
