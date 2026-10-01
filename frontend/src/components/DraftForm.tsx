import { useEffect, useRef } from "react";

import { DRAFT_FIELDS } from "../types";
import type { Draft, DraftFieldValue } from "../types";

/** 高亮持续时间（毫秒）：锚点跳转后转写分段保持高亮一会儿。 */
const HIGHLIGHT_MS = 2500;

interface DraftFormProps {
  draft: Draft;
  /** 当前高亮的转写分段 ID 集合（点击字段值时更新，由父组件传入/清除）。 */
  highlightedIds: number[];
  onHighlight: (ids: number[]) => void;
}

/**
 * 病历初稿表单：固定展示 8 字段。
 * 非空字段值可点击，跳转并高亮锚点指向的转写分段；
 * 对话未提及的字段显示"对话未提及"（ADR-0004，不编造）。
 */
export default function DraftForm({ draft, highlightedIds, onHighlight }: DraftFormProps) {
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const lastAnchor = useRef<number[]>([]);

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

  const jumpToAnchors = (value: DraftFieldValue) => {
    onHighlight(value.anchor_segment_ids);
  };

  return (
    <form className="draft-form" onSubmit={(e) => e.preventDefault()}>
      <table className="draft-table">
        <tbody>
          {DRAFT_FIELDS.map(({ key, label }) => {
            const value = draft[key];
            const active = value !== null && value.anchor_segment_ids.some((id) => highlightedIds.includes(id));
            return (
              <tr key={key} className="draft-field">
                <th scope="row">{label}</th>
                <td>
                  {value === null ? (
                    <span className="draft-empty">对话未提及</span>
                  ) : (
                    <button
                      type="button"
                      className={`draft-value${active ? " draft-value-active" : ""}`}
                      title="点击跳转到支持该字段值的转写分段"
                      onClick={() => jumpToAnchors(value)}
                    >
                      {value.text}
                      <span className="draft-anchor-count">
                        （{value.anchor_segment_ids.length} 处转写依据）
                      </span>
                    </button>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </form>
  );
}
