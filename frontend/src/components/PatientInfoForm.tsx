import { useEffect, useRef, useState } from "react";

import type { PatientInfo } from "../types";

interface PatientInfoFormProps {
  patient: PatientInfo;
  /** 整体保存患者信息，返回保存后的值。 */
  onSave: (patient: PatientInfo) => Promise<PatientInfo>;
  /** 定稿后锁定（患者信息随定稿进入导出 PDF，不可再改）。 */
  disabled?: boolean;
}

/**
 * 患者信息编辑区：姓名/性别/年龄为手填的问诊级元数据，随病历保存（不参与抽取）。
 * 定稿后 disabled：输入与保存按钮全部禁用。
 */
export default function PatientInfoForm({ patient, onSave, disabled = false }: PatientInfoFormProps) {
  const [form, setForm] = useState<PatientInfo>(patient);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  // 服务端值更新时同步（只覆盖用户未修改过的项）
  const prev = useRef(patient);
  useEffect(() => {
    setForm((cur) => ({
      name: cur.name === prev.current.name ? patient.name : cur.name,
      gender: cur.gender === prev.current.gender ? patient.gender : cur.gender,
      age: cur.age === prev.current.age ? patient.age : cur.age,
    }));
    prev.current = patient;
  }, [patient]);

  useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );

  const dirty =
    form.name !== patient.name || form.gender !== patient.gender || form.age !== patient.age;

  const handleSave = async () => {
    setSaving(true);
    setError(null);
    try {
      const saved = await onSave({
        name: form.name || null,
        gender: form.gender || null,
        age: form.age || null,
      });
      setForm(saved);
      setSaved(true);
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(() => setSaved(false), 2500);
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存失败，请重试");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="patient-card">
      <div className="patient-row">
        <label>
          姓名
          <input
            className="patient-input"
            placeholder="手填患者姓名"
            value={form.name ?? ""}
            disabled={disabled}
            onChange={(e) => setForm((cur) => ({ ...cur, name: e.target.value }))}
          />
        </label>
        <label>
          性别
          <select
            className="patient-input"
            value={form.gender ?? ""}
            disabled={disabled}
            onChange={(e) => setForm((cur) => ({ ...cur, gender: e.target.value || null }))}
          >
            <option value="">未填写</option>
            <option value="男">男</option>
            <option value="女">女</option>
          </select>
        </label>
        <label>
          年龄
          <input
            className="patient-input"
            placeholder="如 35 或 8个月"
            value={form.age ?? ""}
            disabled={disabled}
            onChange={(e) => setForm((cur) => ({ ...cur, age: e.target.value }))}
          />
        </label>
        <button
          type="button"
          className="draft-save"
          disabled={!dirty || saving || disabled}
          onClick={() => void handleSave()}
        >
          {saving ? "保存中…" : "保存患者信息"}
        </button>
        {saved && !dirty && <span className="draft-saved">已保存</span>}
        {disabled && <span className="muted">已定稿，患者信息随定稿锁定</span>}
      </div>
      {error && <p className="error-text">{error}</p>}
    </div>
  );
}
