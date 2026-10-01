# med-scribe

医患问诊语音转文字，按模板自动生成电子病历。

## Agent skills

### Issue tracker

Issues 记录在 GitHub Issues，通过 `gh` CLI 读写。See `docs/agents/issue-tracker.md`.

### Triage labels

使用默认五个 triage 标签：`needs-triage` / `needs-info` / `ready-for-agent` / `ready-for-human` / `wontfix`。See `docs/agents/triage-labels.md`.

### Domain docs

single-context：根目录 `GLOSSARY.md` + `docs/adr/`。See `docs/agents/domain.md`.
