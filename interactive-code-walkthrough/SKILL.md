---
name: interactive-code-walkthrough
description: Turn a piece of code into an interactive page that shows the original code and explains each line on hover, with the matching Python, example values from a real run, and warnings about logic problems. Use whenever the user wants code explained in an interactive page or artifact, asks for hover explanations, an annotated code viewer or a code lesson page, or says 交互式代码讲解, 逐行讲解网页, 鼠标悬停显示解释, 把这段代码做成可以看的讲解, in any language (TypeScript, Python, PySpark, SQL, R, Palantir Foundry functions). Also use to change or extend a walkthrough page made this way. Not for a quick explanation in chat, a code review, or a narrated video.
---

# Interactive code walkthrough

The result is one HTML page: the user's code on the left, exactly as written, and a card that explains the line or symbol under the pointer. The reader is learning, so the page succeeds when someone new to the language can move down the code line by line and follow the values.

The page design, hover logic, phone layout and dark mode are already in `assets/template.html`. Spend the effort on understanding the code and writing good explanations, and leave the template alone unless the user asks for a different look.

## Files

- `scripts/build.py`: makes the JSON to fill in, checks it against the source, writes the page
- `scripts/check.py`: opens the page in a headless browser and tries it
- `assets/template.html`: the page
- `assets/symbols/*.json`: ready explanations of syntax, in Chinese: `typescript`, `foundry-osdk`
- `references/example-dso.json` with `example-dso.ts`: a finished walkthrough. Read the JSON before writing the first one, to see the expected depth and tone

## Steps

### 1. Save the code exactly

Write the code to a file with its real extension, unchanged: comments, blank lines and odd formatting included. The user compares the page with their own editor, so a tidied line looks like an error. If the code came as a picture or is cut off, ask for the text. If it holds a password, key or token, stop and tell the user before putting it on a page.

### 2. Understand it by running it

Before explaining, run the logic on a small invented dataset (three or four rows, round numbers) with the platform parts stubbed out: a Foundry client becomes a list, a Spark table becomes a few rows. This gives two things that reading alone does not:

- **Example values** for the page. Take every number in an `example` from the run.
- **Real problems.** Compare the code with the standard definition of the thing it calculates, and try empty input, missing values, zero, a gap and a negative. Put each finding in the `note` of the line that causes it. The user validates models, so a wrong formula explained as if it were right is the worst outcome. Say plainly when the code departs from the standard method, and give both results on the same data.

### 3. Make the JSON and fill it in

```bash
python3 scripts/build.py scaffold code.ts walkthrough.json        # Chinese interface; --ui en for English
```

Every code line is already there. Fill in or delete each `TODO`:

| Field | Content |
|---|---|
| `title` | Two to six words, e.g. `DSO 代码逐行讲解` |
| `search` | Two to four plain English sentences about the page, under 600 characters |
| `peer_label` | Label for the comparison code; `null` when the code is already Python |
| `start_line` | The line shown on opening: pick one that shows off the page, not line 1 |
| `data_note`, `data_table` | The invented dataset, and a note that it is invented; first row is the header |
| `symbols_from` | Symbol files to load, e.g. `["foundry-osdk", "typescript"]` |
| `symbols` | Extra symbols for this code. These win over the loaded ones |
| `lines` | `{"section": "…"}` starts a section; three to seven sections, named by purpose (按月汇总), not by syntax |

For each line:

| Field | Content |
|---|---|
| `say` | Required. One to three short sentences |
| `peer` | The matching Python for this line only, with its indentation. Leave out where there is none |
| `example` | The value at this line in the run. In a loop, give each pass: `100 − 60 = 40，然后 40 − 30 = 10` |
| `note` | A trap or a logic problem. Leave out when there is nothing to warn about |
| `comment` | `true` for comment lines; the scaffold sets it |

Symbol entries are `{"name": "??", "match": "\\?\\?", "kind": "keyword", "say": "…"}`. `match` is a regular expression that must work in both Python and JavaScript, without capturing groups. `kind` is `keyword`, `type` or `plain` and only sets the colour. For a language with no symbol file, write 10 to 25 symbols: the syntax that a newcomer would stop at.

### 4. Write explanations that teach

Write in the language the user is learning in. This user normally wants plain Chinese with Python for comparison.

- Say the purpose first and the mechanics second: “把这条记录的账单金额加进去。金额为空时当作 0。”
- Name the actual thing (`这个月的收款`), not the syntax category (`变量`).
- Say why, where the code looks odd: why `let` and not `const`, why the month is one too high.
- Translate code comments and docstrings as well. They are part of what the reader sees.
- A closing bracket gets a few words: what ended, and what is true from here on.
- When several lines form one statement, the first says so (“这三行是一个 if/else”), and each says its own part.
- Keep line explanations about this line, and put general syntax into `symbols`, so it is written once and the line stays short.

### 5. Build and check

```bash
python3 scripts/build.py build code.ts walkthrough.json out/index.html
python3 scripts/check.py out/index.html code.ts out/shots
```

`build.py` stops when a line differs from the source, has no explanation or still says TODO. `check.py` needs Playwright; without it, open the page another way or tell the user that it was not tried in a browser. Look at the 1280 and 720 screenshots once.

### 6. Deliver

Where the session can publish artifacts, publish `out/index.html` as a custom page (list the artifact types first if the session's rules say so; none of them fits this). It is private to the user until they share it. If the user called the code confidential, or publishing is not available, send the HTML file instead: it works by itself, and only the web fonts need a connection.

In the reply, say in a few short lines what hovering, clicking and the section buttons do, and name any logic problem found, since the user may not open that line. Do not paste the explanations into the chat.

## Changing a page later

Edit `walkthrough.json`, never the built HTML, then build, check and publish to the same artifact so the link stays valid. If the JSON is gone, recover `lines` and `symbols` from `const W = …` in the page. When the user asks in chat about a line that the page explains badly, answer in chat and offer to improve that line on the page.
