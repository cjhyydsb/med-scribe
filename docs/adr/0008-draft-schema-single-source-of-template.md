# draft.schema.json 为模板唯一源

模板的字段键（properties/required）、中文名（title）、展示顺序（x-field-order）、空值文案（x-empty-field-label）以 backend/app/contracts/draft.schema.json 为唯一源：后端 template module 加载契约构建字段描述符，extraction/pdf_export/fake_extractor/db 全部消费其派生视图（pdf_export 原 FIELD_LABELS 删除）。前端 types.ts 保留手写副本但注释强指向契约——TS 类型是编译期概念，为 8 个字段引入 codegen 过度；后端测试钉住 schema 内容充当漂移警报，codegen 留给多模板启动或字段漂移造成真实事故时再上。Ollama format 忽略 x- 扩展键，对真实 LLM 接入方无副作用。
