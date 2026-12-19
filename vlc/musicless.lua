-- Musicless: VLC extension, fully automatic.
-- Tick "Musicless" in the View menu. Every local media file you play keeps playing
-- normally; it is then switched to a stream where each ~20 s chunk is music-free if it
-- is ready, and uses the original audio otherwise:  clean[i] ? clean[i] : original[i]
local CMD     = "musicless"      -- absolute path if not in VLC's PATH
local THREADS = 2                -- fewer threads = less noticeable load
-- extra arguments for network streams, e.g. '--header "Referer: https://example.com/" --user-agent "Mozilla/5.0"'
local LIVE_ARGS = ""
local LIVE_SCHEMES = { http=1, https=1, rtmp=1, rtsp=1, mms=1, mmsh=1 }
local EXTS = { mp4=1, mkv=1, mov=1, webm=1, avi=1, m4v=1, ts=1, flv=1, wmv=1, mpg=1, mpeg=1,
               mp3=1, m4a=1, flac=1, wav=1, ogg=1, opus=1, aac=1 }

local active, busy, last_id = false, false, nil

local function q(s) return "'" .. (s:gsub("'", "'\\''")) .. "'" end
local function exists(p) local f = io.open(p, "r"); if f then f:close() return true end return false end
local function djb2(s) local h = 5381 for i = 1, #s do h = (h * 33 + s:byte(i)) % 4294967296 end return string.format("%08x", h) end
-- vlc.misc is not available in every VLC build/context, so everything below tolerates its absence
local function dying() return vlc.misc and vlc.misc.should_die and vlc.misc.should_die() end
local function sleep(sec)
  if vlc.misc and vlc.misc.mwait and vlc.misc.mdate then
    vlc.misc.mwait(vlc.misc.mdate() + math.floor(sec * 1000000))
  else
    os.execute("sleep " .. sec)
  end
end
local function log(msg)
  pcall(function() vlc.msg.err("[musicless] " .. tostring(msg)) end)
  local f = io.open("/tmp/musicless-lua.log", "a")
  if f then f:write(os.date("%H:%M:%S "), tostring(msg), "\n") f:close() end
end
local function osd(msg)
  pcall(function() vlc.osd.message(msg, vlc.osd.channel_register(), "top-right", 3000000) end)
end
local function cache_dir()
  local ok, home = pcall(os.getenv, "HOME")
  if (not ok or not home or home == "") and vlc.misc and vlc.misc.homedir then home = vlc.misc.homedir() end
  if not home or home == "" then home = "/tmp" end
  return home .. "/.cache/musicless/stream"
end
local function current_seconds()
  local ok, t = pcall(function() return vlc.var.get(vlc.object.input(), "time") end)
  if ok and tonumber(t) and tonumber(t) > 0 then return tonumber(t) / 1000000 end
  local ok2, pos = pcall(function() return vlc.var.get(vlc.object.input(), "position") end)
  local ok3, dur = pcall(function() return vlc.input.item():duration() end)
  if ok2 and ok3 and tonumber(pos) and tonumber(dur) and tonumber(dur) > 0 then return tonumber(pos) * tonumber(dur) end
  return 0
end
local function server_alive(dir)
  local r = os.execute("kill -0 $(cat " .. q(dir .. "/lock") .. " 2>/dev/null) 2>/dev/null")
  return r == 0 or r == true
end

function descriptor()
  return {
    title = "Musicless",
    version = "0.6",
    shortdesc = "Remove music automatically",
    description = "Tick to enable: plays a stream with music-free chunks where ready, original audio otherwise",
    capabilities = { "input-listener", "playing-listener" },
  }
end

local function process(src, orig_id)
  local base = src:match("([^/]+)$") or "media"
  local dir = cache_dir() .. "/" .. base:gsub("[^%w]", "_"):sub(1, 40) .. "_" .. djb2(src)
  os.execute("mkdir -p " .. q(dir))

  if not server_alive(dir) then
    os.remove(dir .. "/ready")
    os.remove(dir .. "/failed")
    os.execute("(nice -n 19 " .. CMD .. " --serve --threads " .. THREADS
      .. " --start " .. string.format("%.1f", current_seconds()) .. " " .. q(src) .. " " .. q(dir)
      .. " || touch " .. q(dir .. "/failed") .. ") >" .. q(dir .. "/log.txt") .. " 2>&1 &")
  end

  -- the original keeps playing (with its music) while the stream is prepared
  local waited = 0
  while not exists(dir .. "/ready") do
    if not active or dying() then return end
    if exists(dir .. "/failed") then osd("Musicless failed, see " .. dir .. "/log.txt") return end
    if vlc.playlist.current() ~= orig_id then return end   -- user moved on
    if waited > 900 then return end
    sleep(0.5)
    waited = waited + 0.5
  end

  local f = io.open(dir .. "/ready", "r")
  local port = f and f:read("*l") or nil
  if f then f:close() end
  if not port then return end

  local target = current_seconds()      -- where the viewer is right now
  log(string.format("switching at t=%.1fs", target))
  local opts = {}
  if target > 2 then opts = { "start-time=" .. string.format("%.2f", target) } end

  vlc.playlist.add({ { path = "http://127.0.0.1:" .. port .. "/playlist.m3u8", name = base .. " [no music]", options = opts } })
  pcall(function()
    local pl = vlc.playlist.get("playlist", false)
    vlc.playlist.gotoitem(pl.children[#pl.children].id)
  end)
  pcall(vlc.playlist.delete, orig_id)

  -- make sure we resume where we were (start-time is not honored everywhere)
  if target > 2 then
    local seeks = 0
    for _ = 1, 80 do
      sleep(0.25)
      local item = vlc.input.item()
      local on_stream = item and (item:uri() or ""):find("127.0.0.1", 1, true)
      local okc, cur = pcall(function() return vlc.var.get(vlc.object.input(), "time") end)
      if on_stream and okc and tonumber(cur) then
        if tonumber(cur) / 1000000 >= target - 3 then break end
        if seeks >= 3 then break end
        seeks = seeks + 1
        pcall(function() vlc.var.set(vlc.object.input(), "time", math.floor(target * 1000000)) end)
        log(string.format("seek to %.1fs (was %.1fs)", target, tonumber(cur) / 1000000))
      end
    end
  end
  osd("Musicless on")
end

local function process_live(uri, orig_id)
  local dir = cache_dir() .. "/live_" .. djb2(uri)
  os.execute("mkdir -p " .. q(dir))
  if not server_alive(dir) then
    os.remove(dir .. "/ready")
    os.remove(dir .. "/failed")
    os.execute("(nice -n 19 " .. CMD .. " --live --threads " .. THREADS .. " " .. LIVE_ARGS .. " " .. q(uri) .. " " .. q(dir)
      .. " || touch " .. q(dir .. "/failed") .. ") >" .. q(dir .. "/log.txt") .. " 2>&1 &")
  end
  osd("Musicless: preparing the stream (original keeps playing)")
  local waited = 0
  while not exists(dir .. "/ready") do
    if not active or dying() then return end
    if exists(dir .. "/failed") then osd("Musicless failed, see " .. dir .. "/log.txt") return end
    if vlc.playlist.current() ~= orig_id then return end
    if waited > 180 then osd("Musicless timed out, see " .. dir .. "/log.txt") return end
    sleep(0.5)
    waited = waited + 0.5
  end
  local f = io.open(dir .. "/ready", "r")
  local port = f and f:read("*l") or nil
  if f then f:close() end
  if not port then return end
  log("live switch to port " .. port)
  vlc.playlist.add({ { path = "http://127.0.0.1:" .. port .. "/live.m3u8", name = "[no music] live stream" } })
  pcall(function()
    local pl = vlc.playlist.get("playlist", false)
    vlc.playlist.gotoitem(pl.children[#pl.children].id)
  end)
  pcall(vlc.playlist.delete, orig_id)
  osd("Musicless on (live, a few seconds behind)")
end

local function handle()
  if not active or busy then return end
  local item
  for _ = 1, 10 do                       -- the item can be unset for a moment after the event
    item = vlc.input.item()
    if item then break end
    sleep(0.2)
  end
  if not item then return end
  local id = vlc.playlist.current()
  if id == last_id then return end
  local uri = item:uri()
  if not uri then return end
  local scheme = (uri:match("^(%a+)://") or ""):lower()
  local job
  if scheme == "file" then
    local src = vlc.strings.decode_uri((uri:gsub("^file://", "")))
    local ext = (src:match("%.([^./]+)$") or ""):lower()
    if not EXTS[ext] then return end
    job = function() return process(src, id) end
  elseif LIVE_SCHEMES[scheme] and not uri:find("127.0.0.1", 1, true) then
    job = function() return process_live(uri, id) end
  else
    return
  end
  last_id = id
  busy = true
  local ok, err = pcall(job)
  busy = false
  if not ok then log(err) osd("Musicless error: " .. tostring(err)) end
end

local function safe_handle()
  local ok, err = pcall(handle)
  if not ok then busy = false log(err) osd("Musicless error: " .. tostring(err)) end
end

function activate()
  active = true
  osd("Musicless enabled")
  pcall(function() safe_handle() end)
end

function deactivate() active = false end
function close() vlc.deactivate() end
function input_changed() safe_handle() end
function playing_changed() safe_handle() end
