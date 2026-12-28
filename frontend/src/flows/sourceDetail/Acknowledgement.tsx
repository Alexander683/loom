import { useState } from "react";
import { updateKnowledgeSource } from "../../api/knowledgeSources";
import { confirmAction } from "../../components/ConfirmDialog";
import { Alert, MetaRow } from "../../components/ui";
import { BusyButton } from "../../components/ui/BusyButton";
import { humanizeError } from "../../lib/errorWords";
import { type AccessRule, readerPolicyShort, renewMessage } from "../../lib/knowledgeSources";

/**
 * A collection-wide source's acknowledgement, in the Library column's words, and its
 * administrator's Renew: a dry run of `knowledge.source.update` answers what the source
 * exposes and its readers now, and the confirm sends its hash as `collection_wide_ack`,
 * which stores the acknowledgement at today's count. Any other source shows no row.
 */
export function Acknowledgement({
  org,
  namespace,
  name,
  rule,
  admin,
  onRenewed,
}: {
  org: string;
  namespace: string;
  name: string;
  rule: AccessRule | null | undefined;
  admin: boolean;
  /** The server stored the renewed acknowledgement. */
  onRenewed: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  if (rule?.reader_policy !== "collection_wide" || (!rule.acknowledged_at && !admin)) return null;
  const renew = async () => {
    setBusy(true);
    setError(null);
    try {
      const id = { org, namespace };
      const preview = await updateKnowledgeSource(id, name, { dry_run: true });
      if (!preview.ack_hash) return;
      const ok = await confirmAction({
        title: "Renew the acknowledgement?",
        message: renewMessage(preview.reader_count ?? 0, preview.exposure ?? null),
        confirmLabel: "Renew",
      });
      if (!ok) return;
      await updateKnowledgeSource(id, name, { collection_wide_ack: preview.ack_hash });
      onRenewed();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };
  return (
    <MetaRow label="Acknowledgement">
      <span>{rule.acknowledged_at ? readerPolicyShort(rule) : "Not acknowledged"}</span>
      {admin && (
        <BusyButton type="secondary" htmlType="button" busy={busy} onClick={() => void renew()}>
          Renew
        </BusyButton>
      )}
      {error !== null && <Alert role="alert" state="danger" text={humanizeError(error)} />}
    </MetaRow>
  );
}
