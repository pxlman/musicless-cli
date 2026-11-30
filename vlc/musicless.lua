-- Musicless: VLC extension. One click: processes the current file in ~1-minute
-- chunks in the background (low priority) and plays the result as it is produced.
local CMD     = "musicless"                       -- absolute path if not in VLC's PATH
local CACHE   = (os.getenv("HOME") or "") .. "/.cache/musicless/stream"
local THREADS = 2                                 -- fewer threads = less noticeable load

local dlg, status

local function q(s) return "'" .. (s:gsub("'", "'\\''")) .. "'" end
local function exists(p) local f = io.open(p, "r"); if f then f:close() return true end return false end
local function set(msg) if status then status:set_text(msg) end if dlg then dlg:update() end end
local function djb2(s) local h = 5381 for i = 1, #s do h = (h * 33 + s:byte(i)) % 4294967296 end return string.format("%08x", h) end

function descriptor()
  return {
    title = "Musicless",
    version = "0.2",
    shortdesc = "Remove music, keep voices (streaming)",
    description = "Runs the musicless CLI in chunks and plays the result while it is processed",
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
    set("Preparing first minutes...")
    local waited = 0
    while not exists(dir .. "/ready") do
      if exists(dir .. "/failed") then set("Failed, see " .. dir .. "/log.txt") return end
      if waited > 600 then set("Timed out, see " .. dir .. "/log.txt") return end
      vlc.misc.mwait(vlc.misc.mdate() + 500000)
      waited = waited + 0.5
    end
  end

  vlc.playlist.add({ { path = vlc.strings.make_uri(dir .. "/playlist.m3u8"), name = "[musicless] " .. base } })
  pcall(function()
    local pl = vlc.playlist.get("playlist", false)
    vlc.playlist.gotoitem(pl.children[#pl.children].id)
  end)
  set("Playing (processing continues in background)")
end

function activate()
  dlg = vlc.dialog("Musicless")
  status = dlg:add_label("Ready", 1, 1, 1, 1)
  dlg:add_button("Remove music (current item)", start, 1, 2, 1, 1)
  dlg:show()
end

function deactivate() if dlg then dlg:delete() dlg = nil end end
function close() vlc.deactivate() end
