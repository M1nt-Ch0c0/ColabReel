import type { MutableRefObject, ReactNode, RefObject } from 'react'
import type { DshStatus } from '../../../api/types'
import { AgentComposer, type StashedSlashDraft } from '../AgentComposer'
import { AgentStatusCapsule } from '../AgentStatusCapsule'
import { ModelPicker } from '../ModelPicker'
import type { CommandState, SlashCommand } from '../slashCommands'
import type { useChatImages } from '../useChatImages'

interface AgentComposerBarProps {
  textareaRef: RefObject<HTMLTextAreaElement | null>
  session: string
  images: ReturnType<typeof useChatImages>
  value: string
  onChange: (v: string) => void
  placeholder: string
  disabled: boolean
  submitDisabled?: boolean
  busy: boolean
  stopping: boolean
  commands: SlashCommand[]
  commandState: CommandState
  onSubmit: (text: string) => void
  onCommand: (cmd: SlashCommand, args: string) => void
  onStop: () => void
  slashOpen: boolean
  onSlashOpenChange: (open: boolean) => void
  modelOpen: boolean
  onModelOpenChange: (open: boolean) => void
  modelQuery: string
  onOpenModelPicker: () => void
  onOpenHostSettings: () => void
  onOpenSettingsTab: () => void
  dsh: DshStatus | null
  banner: ReactNode
  stashedDraftRef?: MutableRefObject<StashedSlashDraft | null>
}

export function AgentComposerBar({
  textareaRef, session, images, value, onChange, placeholder, disabled, submitDisabled, busy, stopping,
  commands, commandState, onSubmit, onCommand, onStop, slashOpen, onSlashOpenChange,
  modelOpen, onModelOpenChange, modelQuery, onOpenModelPicker, onOpenHostSettings,
  onOpenSettingsTab, dsh, banner, stashedDraftRef,
}: AgentComposerBarProps) {
  return (
    <AgentComposer
      textareaRef={textareaRef}
      session={session}
      images={images}
      value={value}
      onChange={onChange}
      placeholder={placeholder}
      disabled={disabled}
      submitDisabled={submitDisabled}
      busy={busy}
      stopping={stopping}
      commands={commands}
      commandState={commandState}
      onSubmit={onSubmit}
      onCommand={onCommand}
      onStop={onStop}
      slashOpen={slashOpen}
      suppressSlashAutoOpen={modelOpen}
      onSlashOpenChange={openNext => {
        if (openNext) onModelOpenChange(false)
        onSlashOpenChange(openNext)
      }}
      onBeforeSlashOpen={() => onModelOpenChange(false)}
      stashedDraftRef={stashedDraftRef}
      banner={banner}
      status={
        <>
          <AgentStatusCapsule
            dsh={dsh}
            onOpenSettings={onOpenHostSettings}
            onOpenModels={onOpenModelPicker}
            onOpenPlugins={onOpenSettingsTab}
          />
          <ModelPicker
            dsh={dsh}
            open={modelOpen}
            onOpenChange={openNext => {
              if (openNext) onSlashOpenChange(false)
              onModelOpenChange(openNext)
            }}
            initialQuery={modelQuery}
            onOpenSettings={onOpenHostSettings}
          />
        </>
      }
    />
  )
}
