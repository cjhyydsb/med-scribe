export type ConsultationStatus = "pending" | "transcribing" | "transcribed" | "failed";

export interface ConsultationSummary {
  id: string;
  status: ConsultationStatus;
  audio_file_name: string;
  created_at: string;
}

export interface TranscriptSegment {
  speaker: string;
  start_ms: number;
  end_ms: number;
  text: string;
}

export interface ConsultationDetail extends ConsultationSummary {
  error_message: string | null;
  segments: TranscriptSegment[];
}
