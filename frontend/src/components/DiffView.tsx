import { DRAFT_FIELDS } from "../types";
import type { FieldDiff } from "../types";

/** 字段键 → 中文标签。 */
const LABELS: Record<string, string> = Object.fromEntries(
  DRAFT_FIELDS.map(({ key, label }) => [key, label]),
);

function text(value: string | null): string {
  return value ?? "（对话未提及）";
}

/** 初稿与定稿的字段级差异：只展示真正改动的字段（改前/改后）。 */
export default function DiffView({ changes }: { changes: FieldDiff[] }) {
  if (changes.length === 0) {
    return <p className="muted">定稿与初稿一致，没有字段被修改。</p>;
  }
  return (
    <table className="diff-table">
      <thead>
        <tr>
          <th>字段</th>
          <th>初稿（改前）</th>
          <th>定稿（改后）</th>
        </tr>
      </thead>
      <tbody>
        {changes.map((change) => (
          <tr key={change.field_key}>
            <th scope="row">{LABELS[change.field_key] ?? change.field_key}</th>
            <td className="diff-before">{text(change.draft_text)}</td>
            <td className="diff-after">{text(change.final_text)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
