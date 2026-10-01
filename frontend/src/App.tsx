import { BrowserRouter, Route, Routes } from "react-router-dom";

import ConsultationDetailPage from "./pages/ConsultationDetailPage";
import ConsultationListPage from "./pages/ConsultationListPage";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<ConsultationListPage />} />
        <Route path="/consultations/:id" element={<ConsultationDetailPage />} />
        <Route path="*" element={<p className="page muted">页面不存在，请返回问诊列表。</p>} />
      </Routes>
    </BrowserRouter>
  );
}
