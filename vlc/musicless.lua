-- Musicless: VLC extension. One click: processes the first ~1 minute, starts playing it,
-- and keeps processing the next chunks in the background while the video plays.
local CMD     = "musicless"                       -- absolute path if not in VLC's PATH
local MODE    = "hls"                             -- "hls" (gapless) or "queue" (fallback: enqueue chunk by chunk)
local CACHE   = (os.getenv("HOME") or "") .. "/.cache/musicless/stream"
local THREADS = 2                                 -- fewer threads = less noticeable load

local dlg, status

local function q(s) return "'" .. (s:gsub("'", "'\\''")) .. "'" end
local function exists(p) local f = io.open(p, "r"); if f then f:close() return true end return false end
local function set(msg) if status then status:set_text(msg) end if dlg then dlg:update() end end
local function djb2(s) local h = 5381 for i = 1, #s do h = (h * 33 + s:byte(i)) % 4294967296 end return string.format("%08x", h) end
local function dying() return vlc.misc.should_die and vlc.misc.should_die() end
local function sleep(sec) vlc.misc.mwait(vlc.misc.mdate() + math.floor(sec * 1000000)) end
local function ended(dir)
  local f = io.open(dir .. "/playlist.m3u8", "r")
  if not f then return false end
  local t = f:read("*a"); f:close()
  return t:find("#EXT-X-ENDLIST", 1, true) ~= nil
end

function descriptor()
  return {
    title = "Musicless",
    version = "0.3",
    shortdesc = "Remove music, keep voices (semi-realtime)",
    description = "Plays after the first chunk is ready; later chunks are processed during playback",
    capabilities = {},
  }
end

local function start()
  local item = vlc.input.item()
  if not item then set("Nothing is playing") return end
  local uri = item:uri()
  if not uri:match("^file://") then set("Only local files are supported") return end
  local src = vlc.strings.decode_uri((uri:gsub("^file://", "")))
  local base = src:match("([^/]+)$") or "media"
  local dir = CACHE .. "/" .. base:gsub("[^%w]", "_"):sub(1, 40) .. "_" .. djb2(src)

  os.execute("mkdir -p " .. q(dir))
  if not exists(dir .. "/ready") then
    os.remove(dir .. "/failed")
    os.execute("(nice -n 19 " .. CMD .. " --stream --threads " .. THREADS .. " " .. q(src) .. " " .. q(dir)
      .. " || touch " .. q(dir .. "/failed") .. ") >" .. q(dir .. "/log.txt") .. " 2>&1 &")
    set("Processing first minute...")
    local waited = 0
    while not exists(dir .. "/ready") do
      if dying() then return end
      if exists(dir .. "/failed") then set("Failed, see " .. dir .. "/log.txt") return end
      if waited > 600 then set("Timed out, see " .. dir .. "/log.txt") return end
      sleep(0.5)
      waited = waited + 0.5
    end
  end

  local first = (MODE == "queue") and (dir .. "/seg_00000.ts") or (dir .. "/playlist.m3u8")
  vlc.playlist.add({ { path = vlc.strings.make_uri(first), name = "[musicless] " .. base } })
  pcall(function()
    local pl = vlc.playlist.get("playlist", false)
    vlc.playlist.gotoitem(pl.children[#pl.children].id)
  end)
  set("Playing, next chunks are processed in the background")

  if MODE == "queue" then
    local n = 1
    while not dying() do
      local p = dir .. string.format("/seg_%05d.ts", n)
      if exists(p) then
        vlc.playlist.enqueue({ { path = vlc.strings.make_uri(p), name = "[musicless] " .. base .. " #" .. (n + 1) } })
        n = n + 1
      elseif ended(dir) or exists(dir .. "/failed") then
        break
      else
        sleep(1)
      end
    end
    set("All chunks queued")
  end
end

function activate()
  dlg = vlc.dialog("Musicless")
  status = dlg:add_label("Ready", 1, 1, 1, 1)
  dlg:add_button("Remove music (current item)", start, 1, 2, 1, 1)
  dlg:show()
end

function deactivate() if dlg then dlg:delete() dlg = nil end end
function close() vlc.deactivate() end
