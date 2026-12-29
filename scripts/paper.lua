-- For the PDF alone: long names in code type may break, wide tables get columns by what is in them, and a table keeps its lead-in and first rows together.
local BREAK = "[/%._,=%-]"
local tex = { ["\\"] = "\\textbackslash{}", ["{"] = "\\{", ["}"] = "\\}", ["$"] = "\\$", ["&"] = "\\&", ["#"] = "\\#", ["%"] = "\\%", ["_"] = "\\_", ["^"] = "\\textasciicircum{}", ["~"] = "\\textasciitilde{}", ["-"] = "-", ["'"] = "\\textquotesingle{}", ["`"] = "\\textasciigrave{}" }

function Code(el)
  local out, run = {}, 0
  for _, c in utf8.codes(el.text) do
    local ch = utf8.char(c)
    out[#out + 1] = ch == " " and "\\ \\allowbreak{}" or (tex[ch] or ch)
    run = (ch == " " or ch:match(BREAK)) and 0 or run + 1
    if ch:match(BREAK) or run >= 12 and ch:match("%d") then out[#out + 1] = "\\allowbreak{}" end
  end
  return pandoc.RawInline("latex", "\\texttt{" .. table.concat(out) .. "}")
end

local function longest(text)  -- the longest piece that cannot be broken
  local most = 0
  for w in text:gmatch("[^%s/%-]+") do most = math.max(most, utf8.len(w) or #w) end
  return most
end

local LINE = 98  -- letters across the page, about
local function columns(t)
  local n = #t.colspecs
  local least, all, widest = {}, {}, {}
  for i = 1, n do least[i], all[i], widest[i] = 2, 1, 1 end
  local function row(r, head)
    for i, cell in ipairs(r.cells) do
      local text = pandoc.utils.stringify(pandoc.Pandoc(cell.contents):walk({ RawInline = function(x) return pandoc.Str((x.text:gsub("\\texttt", ""):gsub("\\allowbreak{}", "\u{200b}"):gsub("[\\{}]", ""):gsub("\u{200b}", "-"))) end }))
      local len = utf8.len(text) or #text
      least[i] = math.max(least[i], math.min(longest(text), 16) + (head and 1 or 0))
      all[i], widest[i] = all[i] + len, math.max(widest[i], len)
    end
  end
  for _, r in ipairs(t.head.rows) do row(r, true) end
  for _, b in ipairs(t.bodies) do for _, r in ipairs(b.body) do row(r) end end
  local natural = 0
  for i = 1, n do natural = natural + widest[i] + 2 end
  if natural <= LINE then
    for i = 1, n do t.colspecs[i] = { t.colspecs[i][1], nil } end
    return t
  end
  local spent, want, rest = 0, {}, 0
  for i = 1, n do
    spent = spent + least[i] + 2
    want[i] = math.max(math.min(math.sqrt(all[i] * widest[i]), 4 * widest[i]) ^ 0.75 , 1)
    if widest[i] <= least[i] then want[i] = 0 end
    rest = rest + want[i]
  end
  local room = math.max(LINE - spent, 0)
  local total, w = 0, {}
  for i = 1, n do
    w[i] = least[i] + 2 + (rest > 0 and room * want[i] / rest or 0)
    total = total + w[i]
  end
  for i = 1, n do t.colspecs[i] = { t.colspecs[i][1], w[i] / total } end
  return t
end

local function figures(blocks)  -- a figure and its caption, which is the slanted paragraph under it, stay on one page
  local out, i = pandoc.List(), 1
  while i <= #blocks do
    local b, after = blocks[i], blocks[i + 1]
    if b.t == "Para" and #b.content == 1 and b.content[1].t == "Image" and after and after.t == "Para" and after.content[1].t == "Emph" then
      out:insert(pandoc.RawBlock("latex", "\\par\\noindent\\begin{minipage}{\\linewidth}\\setlength{\\parskip}{6pt}\\setlength{\\parindent}{0pt}"))
      out:extend({ b, after })
      out:insert(pandoc.RawBlock("latex", "\\end{minipage}\\par\\medskip"))
      i = i + 2
    else
      out:insert(b)
      i = i + 1
    end
  end
  return out
end

function Blocks(blocks)
  blocks = figures(blocks)
  local out = pandoc.List()
  for i, b in ipairs(blocks) do
    local after = blocks[i + 1]
    if b.t == "Table" then
      local rows = 0
      for _, body in ipairs(b.bodies) do rows = rows + #body.body end
      out:insert(pandoc.RawBlock("latex", "\\par\\Needspace{" .. (rows <= 12 and math.ceil(rows * 1.8) + 5 or 7) .. "\\baselineskip}\\begingroup" .. (#b.colspecs >= 6 and "\\footnotesize" or "\\small") .. "\\renewcommand{\\arraystretch}{1.18}"))
      out:insert(columns(b))
      out:insert(pandoc.RawBlock("latex", "\\endgroup"))
    else
      local later = blocks[i + 2]
      if b.t == "Header" and after and (after.t == "Table" or later and later.t == "Table" and #pandoc.utils.stringify(after) < 5 * LINE) then
        local rows = 0
        for _, body in ipairs((after.t == "Table" and after or later).bodies) do rows = rows + #body.body end
        out:insert(pandoc.RawBlock("latex", "\\needspace{" .. math.max(14, rows <= 12 and math.ceil(rows * 1.8) + 10 or 12) .. "\\baselineskip}"))
      elseif b.t == "Header" and not (i > 1 and blocks[i - 1].t == "Header") then  -- a heading right under another moves with it
        out:insert(pandoc.RawBlock("latex", "\\needspace{" .. (after and after.t == "Header" and 10 or 6) .. "\\baselineskip}"))
      elseif after and after.t == "Table" and b.t == "Para" then
        local lines = math.ceil((utf8.len(pandoc.utils.stringify(b)) or 0) / LINE)
        if lines <= 5 then out:insert(pandoc.RawBlock("latex", "\\needspace{" .. (lines + 7) .. "\\baselineskip}")) end
      end
      out:insert(b)
      local equation = after and after.t == "Para" and after.content[1].t == "Math" and after.content[1].mathtype == "DisplayMath"
      if b.t == "Para" and equation then
        out:insert(pandoc.RawBlock("latex", "\\nopagebreak"))
      end
    end
  end
  return out
end

return { { Code = Code }, { Blocks = Blocks } }
