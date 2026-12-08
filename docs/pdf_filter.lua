-- PDF-only tweaks (REPORT.md itself is unchanged):
-- 1. Replace images whose file doesn't exist with an italic placeholder note.
-- 2. Tables narrow enough to fit the page use natural column widths (no wrapping).
--    Wider tables keep proportional widths and may break lines after "_",
--    so long H2O model ids wrap instead of running into the next column.
function Image(img)
  local f = io.open(img.src, "r")
  if f then f:close(); return nil end
  return pandoc.Emph({pandoc.Str("[" .. pandoc.utils.stringify(img.caption) .. ": " .. img.src .. "]")})
end

local MAX_NATURAL_CHARS = 100   -- roughly one line of \footnotesize text at 2 cm margins

local function breakable(s)
  local out = {}
  for part, sep in s:gmatch("([^_]*)(_?)") do
    if part ~= "" then table.insert(out, pandoc.Str(part)) end
    if sep ~= "" then table.insert(out, pandoc.RawInline("latex", "\\_\\allowbreak{}")) end
  end
  return out
end

-- Widest cell (in characters) of each column, over header and body rows.
local function natural_width(tbl)
  local widest = {}
  local function scan(rows)
    for _, row in ipairs(rows) do
      for i, cell in ipairs(row.cells) do
        local n = utf8.len(pandoc.utils.stringify(cell.contents)) or 0
        widest[i] = math.max(widest[i] or 0, n)
      end
    end
  end
  scan(tbl.head.rows)
  for _, body in ipairs(tbl.bodies) do scan(body.body) end
  local total = 0
  for _, n in pairs(widest) do total = total + n + 3 end   -- +3 for column padding
  return total
end

function Table(tbl)
  if natural_width(tbl) <= MAX_NATURAL_CHARS then
    for i, spec in ipairs(tbl.colspecs) do
      tbl.colspecs[i] = {spec[1], pandoc.ColWidthDefault}
    end
    return tbl
  end
  return pandoc.walk_block(tbl, {
    Str = function(el) if el.text:find("_") then return breakable(el.text) end end,
  })
end
