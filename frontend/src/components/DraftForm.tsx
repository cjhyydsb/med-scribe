import { useEffect, useRef, useState } from "react";

import { DRAFT_FIELDS } from "../types";
import type { Draft, DraftFieldKey, DraftFieldValue } from "../types";

/** 高亮持续时间（毫秒）：锚点跳转后转写分段保持高亮一会儿。 */
const HIGHLIGHT_MS = 2500;

interface DraftFormProps {
  /** edit：初稿就绪后逐字段编辑；readonly：定稿后只读展示定稿内容。 */
  mode: "edit" | "readonly";
  /** edit 态传当前工作副本，readonly 态传定稿。 */
  values: Draft;
  /** 当前高亮的转写分段 ID 集合（点击字段值时更新，由父组件传入/清除）。 */
  highlightedIds: number[];
  onHighlight: (ids: number[]) => void;
  /** 逐字段保存（仅 edit 态）。返回保存后的字段值（清空时为 null）。 */
  onSaveField?: (key: DraftFieldKey, text: string) => Promise<DraftFieldValue | null>;
}

/**
 * 病历表单：固定 8 字段。
 * - edit 态：逐字段编辑保存（对话未提及的字段可手填，置空即恢复"对话未提及"）；
 * - readonly 态：展示定稿内容；
 * 值带锚点时可点击跳转并高亮对应的转写分段（ADR-0004，未提及不编造）。
 */
export default function DraftForm({
  mode,
  values,
  highlightedIds,
  onHighlight,
  onSaveField,
}: DraftFormProps) {
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const lastAnchor = useRef<number[]>([]);
  const prevValues = useRef<Draft>(values);
  const [texts, setTexts] = useState<Record<string, string>>(() =>
    Object.fromEntries(DRAFT_FIELDS.map(({ key }) => [key, values[key]?.text ?? ""])),
  );
  const [savingKey, setSavingKey] = useState<DraftFieldKey | null>(null);
  const [savedKey, setSavedKey] = useState<DraftFieldKey | null>(null);
  const [fieldError, setFieldError] = useState<string | null>(null);
  const savedTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  // 服务端值更新时同步本地文本：只覆盖用户未修改过的字段
  useEffect(() => {
    setTexts((prev) => {
      const next = { ...prev };
      for (const { key } of DRAFT_FIELDS) {
        const oldServer = prevValues.current[key]?.text ?? "";
        if (prev[key] === oldServer) next[key] = values[key]?.text ?? "";
      }
      return next;
    });
    prevValues.current = values;
  }, [values]);

  // 高亮随时间自动消退
  useEffect(() => {
    if (highlightedIds.length === 0) return;
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => onHighlight([]), HIGHLIGHT_MS);
    return () => {
      if (timer.current) clearTimeout(timer.current);
    };
  }, [highlightedIds, onHighlight]);

  // 首个锚点分段滚动到可视区域
  useEffect(() => {
    if (highlightedIds.length === 0 || highlightedIds === lastAnchor.current) return;
    lastAnchor.current = highlightedIds;
    const first = document.querySelector(`[data-segment-id="${highlightedIds[0]}"]`);
    first?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [highlightedIds]);

  useEffect(
    () => () => {
      if (savedTimer.current) clearTimeout(savedTimer.current);
    },
    [],
  );

  const jumpToAnchors = (value: DraftFieldValue) => {
    onHighlight(value.anchor_segment_ids);
  };

  const handleSave = async (key: DraftFieldKey) => {
    if (!onSaveField) return;
    setSavingKey(key);
    setFieldError(null);
    try {
      const saved = await onSaveField(key, texts[key] ?? "");
      setTexts((prev) => ({ ...prev, [key]: saved?.text ?? "" }));
      setSavedKey(key);
      if (savedTimer.current) clearTimeout(savedTimer.current);
      savedTimer.current = setTimeout(() => setSavedKey(null), 2500);
    } catch (err) {
      setFieldError(err instanceof Error ? err.message : "保存失败，请重试");
    } finally {
      setSavingKey(null);
    }
  };

  return (
    <form className="draft-form" onSubmit={(e) => e.preventDefault()}>
      <table className="draft-table">
        <tbody>
          {DRAFT_FIELDS.map(({ key, label }) => {
            const value = values[key];
            const serverText = value?.text ?? "";
            const localText = texts[key] ?? "";
            const dirty = mode === "edit" && localText !== serverText;
            const active =
              value !== null &&
              value.anchor_segment_ids.some((id) => highlightedIds.includes(id));
            const anchors =
              value !== null && value.anchor_segment_ids.length > 0 ? (
                <button
                  type="button"
                  className={`draft-anchor-count${active ? " draft-anchor-active" : ""}`}
                  title="点击跳转到支持该字段值的转写分段"
                  onClick={() => jumpToAnchors(value)}
                >
                  （{value.anchor_segment_ids.length} 处转写依据）
                </button>
              ) : null;
            return (
              <tr key={key} className="draft-field">
                <th scope="row">{label}</th>
                <td>
                  {mode === "edit" ? (
                    <div className="draft-edit">
                      <textarea
                        className="draft-input"
                        rows={Math.max(2, Math.ceil(localText.length / 40))}
                        placeholder={
                          value === null ? "对话未提及，可手动补充" : "清空后保存即恢复“对话未提及”"
                        }
                        value={localText}
                        onChange={(e) => setTexts((prev) => ({ ...prev, [key]: e.target.value }))}
                      />
                      <div className="draft-edit-actions">
                        <button
                          type="button"
                          className="draft-save"
                          disabled={!dirty || savingKey !== null}
                          onClick={() => void handleSave(key)}
                        >
                          {savingKey === key ? "保存中…" : "保存"}
                        </button>
                        {dirty && <span className="draft-dirty">未保存</span>}
                        {savedKey === key && !dirty && <span className="draft-saved">已保存</span>}
                        {anchors}
                      </div>
                    </div>
                  ) : value === null ? (
                    <span className="draft-empty">对话未提及</span>
                  ) : (
                    <p className="draft-final-text">
                      {value.text} {anchors}
                    </p>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {fieldError && <p className="error-text">{fieldError}</p>}
    </form>
  );
}
